import os
import json
import copy
import statistics
import torch
import torch.nn as nn
import numpy as np

from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from utils import load_config, get_device, set_seed, ensure_dir
from model import build_model
from dataset import HAM10000Dataset
from preprocess import get_train_transforms, get_test_transforms
from dp_secure_utils_v2 import apply_dp
from secure_comm_utils_v2 import (
    generate_key,
    encrypt_state_dict,
    decrypt_state_dict,
    encrypted_payload_metadata,
)


def save_json(data, path):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def make_class_weights(labels, num_classes):
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts[counts == 0] = 1.0
    weights = counts.sum() / counts
    weights = weights / weights.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float32)


def zero_control_from_model(model):
    control = {}
    for name, param in model.named_parameters():
        control[name] = torch.zeros_like(param.detach().cpu())
    return control


def cosine_similarity_state_dict(local_state, global_state):
    local_vecs = []
    global_vecs = []

    for key in local_state.keys():
        if torch.is_tensor(local_state[key]) and torch.is_floating_point(local_state[key]):
            local_vecs.append(local_state[key].detach().float().view(-1).cpu())
            global_vecs.append(global_state[key].detach().float().view(-1).cpu())

    if len(local_vecs) == 0:
        return 1.0

    local_flat = torch.cat(local_vecs)
    global_flat = torch.cat(global_vecs)

    denom = (torch.norm(local_flat) * torch.norm(global_flat)).item()
    if denom == 0:
        return 1.0

    cos_sim = torch.dot(local_flat, global_flat).item() / denom
    cos_sim = max(-1.0, min(1.0, cos_sim))

    return float((cos_sim + 1.0) / 2.0)


def l2_distance_between_states(state_a, state_b):
    sq_sum = 0.0

    for key in state_a.keys():
        if torch.is_tensor(state_a[key]) and torch.is_floating_point(state_a[key]):
            diff = state_a[key].detach().float().cpu() - state_b[key].detach().float().cpu()
            sq_sum += torch.sum(diff ** 2).item()

    return float(np.sqrt(max(sq_sum, 1e-12)))


def weighted_average_state_dict(updates):
    if len(updates) == 0:
        raise ValueError("No client updates received.")

    coeffs = [float(u["num_samples"]) for u in updates]
    total = sum(coeffs)

    if total <= 0:
        coeffs = [1.0 / len(updates)] * len(updates)
    else:
        coeffs = [c / total for c in coeffs]

    new_state = copy.deepcopy(updates[0]["weights"])

    for key in new_state.keys():
        if torch.is_tensor(new_state[key]) and torch.is_floating_point(new_state[key]):
            new_state[key] = torch.zeros_like(new_state[key])
        elif torch.is_tensor(new_state[key]):
            new_state[key] = updates[0]["weights"][key].clone()
        else:
            new_state[key] = copy.deepcopy(updates[0]["weights"][key])

    for key in new_state.keys():
        if not (torch.is_tensor(new_state[key]) and torch.is_floating_point(new_state[key])):
            continue

        for coeff, update in zip(coeffs, updates):
            new_state[key] += update["weights"][key] * coeff

    return new_state


def update_global_control(global_control, updates):
    if len(updates) == 0:
        return global_control

    coeffs = [float(u["num_samples"]) for u in updates]
    total = sum(coeffs)

    if total <= 0:
        coeffs = [1.0 / len(updates)] * len(updates)
    else:
        coeffs = [c / total for c in coeffs]

    new_global_control = copy.deepcopy(global_control)

    for name in new_global_control.keys():
        delta_avg = torch.zeros_like(new_global_control[name])

        for coeff, update in zip(coeffs, updates):
            delta_avg += update["delta_control"][name].detach().cpu() * coeff

        new_global_control[name] = new_global_control[name] + delta_avg

    return new_global_control


def evaluate_global_model(model, test_csv, image_size, batch_size, num_workers, device):
    test_dataset = HAM10000Dataset(
        test_csv,
        transform=get_test_transforms(image_size)
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
    )

    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy().tolist()

            all_preds.extend(preds)
            all_labels.extend(labels.numpy().tolist())

    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)

    unique_pred_classes = len(set(all_preds))
    collapsed = unique_pred_classes <= 1

    return {
        "global_accuracy": float(acc),
        "global_macro_f1": float(macro_f1),
        "global_weighted_f1": float(weighted_f1),
        "unique_predicted_classes": int(unique_pred_classes),
        "collapsed_prediction": bool(collapsed),
    }


def load_optional_warm_start(global_model, cfg, alpha_tag):
    candidate_names = [
        f"best_federated_fedavg_alpha_{alpha_tag}.pth",
        f"best_federated_quality_alpha_{alpha_tag}.pth",
        f"best_federated_similarity_alpha_{alpha_tag}.pth",
        "best_resnet18_centralized_acc.pth",
    ]

    candidate_paths = [
        os.path.join(cfg["paths"]["checkpoints"], name)
        for name in candidate_names
    ]

    for path in candidate_paths:
        if os.path.exists(path):
            state = torch.load(path, map_location="cpu")
            global_model.load_state_dict(state)
            print(f"Warm start loaded from: {path}")
            return path

    print("No warm-start checkpoint found. Training will start from initial pretrained model.")
    return None


class SecureScaffoldClient:
    def __init__(
        self,
        client_id,
        train_csv,
        val_csv,
        model_fn,
        cfg,
        device,
        encryption_key,
    ):
        self.client_id = client_id
        self.train_csv = train_csv
        self.val_csv = val_csv
        self.model_fn = model_fn
        self.cfg = cfg
        self.device = device
        self.encryption_key = encryption_key

        self.batch_size = cfg["training"].get("batch_size", 32)
        self.lr = cfg["training"].get("learning_rate", 1e-3)
        self.num_classes = cfg["data"].get("num_classes", 7)
        self.image_size = cfg["data"].get("image_size", 224)
        self.local_epochs = cfg["federated"].get("local_epochs", 1)
        self.num_workers = cfg["training"].get("num_workers", 0)

        privacy_cfg = cfg.get("privacy", {})
        self.dp_enabled = bool(privacy_cfg.get("enabled", True))
        self.dp_clip_norm = float(privacy_cfg.get("dp_clip_norm", 50.0))
        self.dp_noise_multiplier = float(privacy_cfg.get("dp_noise_multiplier", 1e-4))

        if not os.path.exists(self.train_csv):
            raise FileNotFoundError(f"Client {client_id} train CSV not found: {self.train_csv}")

        if not os.path.exists(self.val_csv):
            raise FileNotFoundError(f"Client {client_id} val CSV not found: {self.val_csv}")

        self.train_dataset = HAM10000Dataset(
            self.train_csv,
            transform=get_train_transforms(self.image_size)
        )

        self.val_dataset = HAM10000Dataset(
            self.val_csv,
            transform=get_test_transforms(self.image_size)
        )

        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=(self.device == "cuda"),
        )

        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=(self.device == "cuda"),
        )

        self.model = None
        self.criterion = None
        self.optimizer = None
        self.client_control = None

    def _build_local_training_objects(self):
        self.model = self.model_fn().to(self.device)

        labels = self.train_dataset.get_labels()
        class_weights = make_class_weights(labels, self.num_classes).to(self.device)

        self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=1e-4
        )

    def set_weights(self, global_state):
        self._build_local_training_objects()
        self.model.load_state_dict(global_state)

    def _train_one_epoch(self, global_control):
        self.model.train()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        steps = 0

        for images, labels in self.train_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad()

            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()

            with torch.no_grad():
                for name, param in self.model.named_parameters():
                    if param.grad is None:
                        continue

                    c_global = global_control[name].to(self.device)
                    c_client = self.client_control[name].to(self.device)

                    param.grad.data = param.grad.data - c_client + c_global

            self.optimizer.step()
            steps += 1

            preds = torch.argmax(outputs, dim=1)

            total_loss += loss.item() * images.size(0)
            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)

        avg_loss = total_loss / max(total_samples, 1)
        avg_acc = total_correct / max(total_samples, 1)

        return avg_loss, avg_acc, steps

    @torch.no_grad()
    def evaluate(self):
        self.model.eval()

        total_loss = 0.0
        total_samples = 0
        all_preds = []
        all_labels = []

        for images, labels in self.val_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            preds = torch.argmax(outputs, dim=1)

            total_loss += loss.item() * images.size(0)
            total_samples += labels.size(0)

            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

        val_loss = total_loss / max(total_samples, 1)
        val_acc = accuracy_score(all_labels, all_preds)
        val_macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
        val_weighted_f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)

        return {
            "val_loss": float(val_loss),
            "accuracy": float(val_acc),
            "macro_f1": float(val_macro_f1),
            "weighted_f1": float(val_weighted_f1),
        }

    def train(self, global_state, global_control):
        self.set_weights(global_state)

        if self.client_control is None:
            self.client_control = copy.deepcopy(global_control)

        old_client_control = copy.deepcopy(self.client_control)
        before_state = copy.deepcopy(global_state)

        train_loss = None
        train_acc = None
        total_steps = 0

        for _ in range(self.local_epochs):
            train_loss, train_acc, steps = self._train_one_epoch(global_control)
            total_steps += steps

        metrics = self.evaluate()
        raw_local_state = copy.deepcopy(self.model.state_dict())

        similarity = cosine_similarity_state_dict(raw_local_state, global_state)
        raw_update_l2 = l2_distance_between_states(raw_local_state, before_state)

        denom = max(float(total_steps) * float(self.lr), 1e-12)

        new_client_control = copy.deepcopy(self.client_control)

        for name, _ in self.model.named_parameters():
            global_tensor = global_state[name].detach().cpu().float()
            local_tensor = raw_local_state[name].detach().cpu().float()
            c_i = self.client_control[name].detach().cpu().float()
            c = global_control[name].detach().cpu().float()

            new_client_control[name] = c_i - c + (global_tensor - local_tensor) / denom

        delta_control = {}
        for name in new_client_control.keys():
            delta_control[name] = new_client_control[name] - old_client_control[name]

        self.client_control = new_client_control

        if self.dp_enabled:
            dp_info = apply_dp(
                local_state=raw_local_state,
                global_state=global_state,
                max_norm=self.dp_clip_norm,
                noise_multiplier=self.dp_noise_multiplier
            )
            final_state = dp_info["state_dict"]
        else:
            final_state = raw_local_state
            dp_info = {
                "original_norm": raw_update_l2,
                "clip_coef": 1.0,
                "noise_std": 0.0,
            }

        encrypted_payload = encrypt_state_dict(final_state, self.encryption_key)
        meta = encrypted_payload_metadata(final_state, encrypted_payload)

        return {
            "weights": final_state,
            "encrypted_weights": encrypted_payload,
            "encryption_meta": meta,
            "num_encrypted_bytes": len(encrypted_payload),
            "num_samples": len(self.train_dataset),
            "train_loss": float(train_loss),
            "train_accuracy": float(train_acc),
            "val_loss": metrics["val_loss"],
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "val_weighted_f1": metrics["weighted_f1"],
            "quality_score": metrics["macro_f1"],
            "similarity": similarity,
            "similarity_score": similarity,
            "update_l2": raw_update_l2,
            "dp_original_norm": float(dp_info["original_norm"]),
            "dp_clip_coef": float(dp_info["clip_coef"]),
            "dp_noise_std": float(dp_info["noise_std"]),
            "delta_control": delta_control,
            "local_steps": int(total_steps),
        }


def train_scaffold_secure(alpha_tag, run_name, display_name):
    set_seed(42)

    cfg = load_config()
    device = get_device()

    clients_root = cfg["paths"]["clients_root"]
    num_clients = int(cfg["federated"]["num_clients"])
    rounds = int(cfg["federated"]["rounds"])

    alpha_dir = os.path.join(clients_root, f"alpha_{alpha_tag}")
    if not os.path.exists(alpha_dir):
        raise FileNotFoundError(f"Alpha directory not found: {alpha_dir}")

    ckpt_dir = os.path.join(cfg["paths"]["checkpoints"], run_name)
    results_dir = os.path.join(cfg["paths"]["results"], run_name)

    ensure_dir(ckpt_dir)
    ensure_dir(results_dir)

    best_ckpt_path = os.path.join(ckpt_dir, f"best_{run_name}.pth")
    latest_ckpt_path = os.path.join(ckpt_dir, f"last_{run_name}.pth")
    history_path = os.path.join(results_dir, f"history_{run_name}.json")
    best_summary_path = os.path.join(results_dir, f"best_summary_{run_name}.json")

    def model_fn():
        return build_model(cfg["training"]["model_name"], cfg["data"]["num_classes"])

    global_model = model_fn().to(device)
    warm_start_path = load_optional_warm_start(global_model, cfg, alpha_tag)

    global_control = zero_control_from_model(global_model)
    encryption_key = generate_key()

    clients = []
    for client_id in range(1, num_clients + 1):
        train_csv = os.path.join(alpha_dir, f"client_{client_id}_train.csv")
        val_csv = os.path.join(alpha_dir, f"client_{client_id}_val.csv")

        client = SecureScaffoldClient(
            client_id=client_id,
            train_csv=train_csv,
            val_csv=val_csv,
            model_fn=model_fn,
            cfg=cfg,
            device=device,
            encryption_key=encryption_key,
        )
        clients.append(client)

    history = []
    best_round = 0
    best_global_macro_f1 = -1.0
    best_global_accuracy = -1.0

    test_csv = cfg["paths"]["test_csv"]
    image_size = cfg["data"].get("image_size", 224)
    batch_size = cfg["training"].get("batch_size", 16)
    num_workers = cfg["training"].get("num_workers", 0)

    print("\n===================================================")
    print(f"Secure FL Training: {display_name}")
    print(f"Run name: {run_name}")
    print("Method: SCAFFOLD")
    print(f"Client split: {alpha_dir}")
    print(f"Checkpoint dir: {ckpt_dir}")
    print(f"Results dir: {results_dir}")
    print("DP settings are read from config.yaml.")
    print("Encryption: enabled")
    print("===================================================\n")

    for rnd in range(rounds):
        print(f"\n=== Round {rnd + 1}/{rounds} [{display_name}] ===")

        global_state_before = copy.deepcopy(global_model.state_dict())
        updates = []

        for client in clients:
            update = client.train(
                global_state=copy.deepcopy(global_state_before),
                global_control=copy.deepcopy(global_control)
            )

            decrypted_state = decrypt_state_dict(
                update["encrypted_weights"],
                encryption_key,
                map_location="cpu"
            )
            update["weights"] = decrypted_state

            print(
                f"Client {client.client_id}: "
                f"samples={update['num_samples']}, "
                f"train_acc={update['train_accuracy']:.4f}, "
                f"val_acc={update['val_accuracy']:.4f}, "
                f"macro_f1={update['val_macro_f1']:.4f}, "
                f"sim={update['similarity_score']:.4f}, "
                f"update_l2={update['update_l2']:.4f}, "
                f"clip={update['dp_clip_coef']:.4f}, "
                f"noise_std={update['dp_noise_std']:.8f}, "
                f"steps={update['local_steps']}, "
                f"enc_bytes={update['num_encrypted_bytes']}"
            )

            updates.append(update)

        aggregated_state = weighted_average_state_dict(updates)
        global_model.load_state_dict(aggregated_state)
        global_control = update_global_control(global_control, updates)

        global_shift_l2 = l2_distance_between_states(global_state_before, aggregated_state)

        global_eval = evaluate_global_model(
            model=global_model,
            test_csv=test_csv,
            image_size=image_size,
            batch_size=batch_size,
            num_workers=num_workers,
            device=device,
        )

        round_info = {
            "round": rnd + 1,
            "run_name": run_name,
            "method": "scaffold",
            "alpha_tag": alpha_tag,
            "warm_start_path": warm_start_path,
            "mean_val_accuracy": float(statistics.mean(u["val_accuracy"] for u in updates)),
            "mean_val_macro_f1": float(statistics.mean(u["val_macro_f1"] for u in updates)),
            "mean_val_weighted_f1": float(statistics.mean(u["val_weighted_f1"] for u in updates)),
            "mean_similarity": float(statistics.mean(u["similarity_score"] for u in updates)),
            "mean_update_l2": float(statistics.mean(u["update_l2"] for u in updates)),
            "global_shift_l2": float(global_shift_l2),
            "global_accuracy": global_eval["global_accuracy"],
            "global_macro_f1": global_eval["global_macro_f1"],
            "global_weighted_f1": global_eval["global_weighted_f1"],
            "unique_predicted_classes": global_eval["unique_predicted_classes"],
            "collapsed_prediction": global_eval["collapsed_prediction"],
            "clients": [
                {
                    "client_id": idx + 1,
                    "num_samples": u["num_samples"],
                    "train_loss": u["train_loss"],
                    "train_accuracy": u["train_accuracy"],
                    "val_loss": u["val_loss"],
                    "val_accuracy": u["val_accuracy"],
                    "val_macro_f1": u["val_macro_f1"],
                    "val_weighted_f1": u["val_weighted_f1"],
                    "quality_score": u["quality_score"],
                    "similarity_score": u["similarity_score"],
                    "update_l2": u["update_l2"],
                    "local_steps": u["local_steps"],
                    "dp_original_norm": u["dp_original_norm"],
                    "dp_clip_coef": u["dp_clip_coef"],
                    "dp_noise_std": u["dp_noise_std"],
                    "num_encrypted_bytes": u["num_encrypted_bytes"],
                    "plaintext_num_bytes": u["encryption_meta"]["plaintext_num_bytes"],
                    "ciphertext_num_bytes": u["encryption_meta"]["ciphertext_num_bytes"],
                    "plaintext_sha256": u["encryption_meta"]["plaintext_sha256"],
                    "ciphertext_sha256": u["encryption_meta"]["ciphertext_sha256"],
                }
                for idx, u in enumerate(updates)
            ],
        }

        history.append(round_info)
        torch.save(global_model.state_dict(), latest_ckpt_path)

        improved = False
        if round_info["global_macro_f1"] > best_global_macro_f1:
            improved = True
        elif (
            round_info["global_macro_f1"] == best_global_macro_f1
            and round_info["global_accuracy"] > best_global_accuracy
        ):
            improved = True

        if improved and not round_info["collapsed_prediction"]:
            best_global_macro_f1 = round_info["global_macro_f1"]
            best_global_accuracy = round_info["global_accuracy"]
            best_round = rnd + 1
            torch.save(global_model.state_dict(), best_ckpt_path)

        print(
            f"Round Summary -> "
            f"mean_val_acc={round_info['mean_val_accuracy']:.4f}, "
            f"mean_macro_f1={round_info['mean_val_macro_f1']:.4f}, "
            f"mean_similarity={round_info['mean_similarity']:.4f}, "
            f"global_shift_l2={round_info['global_shift_l2']:.4f}, "
            f"global_acc={round_info['global_accuracy']:.4f}, "
            f"global_macro_f1={round_info['global_macro_f1']:.4f}, "
            f"collapsed={round_info['collapsed_prediction']}"
        )

        print(
            f"Best so far -> round={best_round}, "
            f"best_global_macro_f1={best_global_macro_f1:.4f}, "
            f"best_global_acc={best_global_accuracy:.4f}"
        )

        save_json(history, history_path)

    if best_round == 0:
        torch.save(global_model.state_dict(), best_ckpt_path)
        best_round = rounds

    summary = {
        "run_name": run_name,
        "method": "scaffold",
        "alpha_tag": alpha_tag,
        "best_round": int(best_round),
        "best_global_macro_f1": float(best_global_macro_f1),
        "best_global_accuracy": float(best_global_accuracy),
        "best_checkpoint": best_ckpt_path,
        "last_checkpoint": latest_ckpt_path,
        "warm_start_path": warm_start_path,
        "history_path": history_path,
        "selection_rule": "best non-collapsed round by global_macro_f1, tie-break by global_accuracy",
    }

    save_json(summary, best_summary_path)

    print("\nSaved:")
    print(best_ckpt_path)
    print(latest_ckpt_path)
    print(history_path)
    print(best_summary_path)