import os
import json
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet18

from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix


# ============================================================
# 1. BASIC SETTINGS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ALPHA_DIR_NAME = "alpha_0_5"

EXPERIMENT_NAME = "scaffold_tuned_alpha05_lr1e-4_ep1_sgd"

CLIENTS_DIR = PROJECT_ROOT / "data" / "clients_5" / ALPHA_DIR_NAME
METADATA_PATH = PROJECT_ROOT / "data" / "metadata" / "HAM10000_metadata_clean.csv"

RESULT_DIR = PROJECT_ROOT / "outputs" / "results" / EXPERIMENT_NAME
CKPT_DIR = PROJECT_ROOT / "outputs" / "checkpoints" / EXPERIMENT_NAME

RESULT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

NUM_CLIENTS = 5
NUM_CLASSES = 7

NUM_ROUNDS = 10
LOCAL_EPOCHS = 1
LOCAL_LR = 1e-4
SERVER_LR = 1.0
BATCH_SIZE = 32
WEIGHT_DECAY = 1e-4

IMAGE_SIZE = 224
NUM_WORKERS = 2

USE_CLASS_WEIGHTS = True
USE_CENTRALIZED_INIT = True

CENTRALIZED_CKPT = PROJECT_ROOT / "outputs" / "checkpoints" / "best_resnet18_centralized_acc.pth"

SEED = 42

LABEL_ORDER = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(LABEL_ORDER)}
IDX_TO_CLASS = {idx: name for name, idx in CLASS_TO_IDX.items()}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# ============================================================
# 3. IMAGE INDEXING
# ============================================================

def build_image_index(project_root: Path):
    """
    Recursively finds all image files inside data folder.
    Creates a mapping:
        image_id -> full image path
    Example:
        ISIC_0024306 -> E:/Thesis/.../ISIC_0024306.jpg
    """
    data_root = project_root / "data"
    image_index = {}

    image_exts = {".jpg", ".jpeg", ".png"}

    for path in data_root.rglob("*"):
        if path.suffix.lower() in image_exts:
            image_index[path.stem] = path

    if len(image_index) == 0:
        raise RuntimeError(
            f"No images found inside {data_root}. "
            f"Check whether HAM10000 images exist inside your data folder."
        )

    print(f"[INFO] Indexed {len(image_index)} images.")
    return image_index


# ============================================================
# 4. DATASET
# ============================================================

class HAMClientDataset(Dataset):
    def __init__(self, csv_path, metadata_df, image_index, transform=None):
        self.csv_path = Path(csv_path)
        self.df = pd.read_csv(self.csv_path)

        self.metadata_df = metadata_df
        self.image_index = image_index
        self.transform = transform

        if "image_id" not in self.df.columns:
            raise ValueError(f"{self.csv_path} does not contain image_id column.")

        # If dx or label column missing, merge with metadata
        if "dx" not in self.df.columns and "label" not in self.df.columns and "target" not in self.df.columns:
            if metadata_df is None:
                raise ValueError(
                    f"{self.csv_path} has no dx/label/target column and metadata is missing."
                )

            self.df = self.df.merge(
                metadata_df,
                on="image_id",
                how="left",
                suffixes=("", "_meta")
            )

        self.labels = self._extract_labels()

    def _extract_labels(self):
        if "label" in self.df.columns:
            return self.df["label"].astype(int).values

        if "target" in self.df.columns:
            return self.df["target"].astype(int).values

        if "dx" in self.df.columns:
            return self.df["dx"].map(CLASS_TO_IDX).astype(int).values

        raise ValueError(f"Could not find label column in {self.csv_path}")

    def __len__(self):
        return len(self.df)

    def _get_image_path(self, row):
        # If your CSV already has path column, use it
        possible_path_cols = ["image_path", "path", "filepath", "file_path", "filename"]

        for col in possible_path_cols:
            if col in row and pd.notna(row[col]):
                p = Path(str(row[col]))

                if p.exists():
                    return p

                p2 = PROJECT_ROOT / str(row[col])
                if p2.exists():
                    return p2

        image_id = str(row["image_id"])

        if image_id in self.image_index:
            return self.image_index[image_id]

        # Sometimes image_id may already contain .jpg
        image_id_stem = Path(image_id).stem
        if image_id_stem in self.image_index:
            return self.image_index[image_id_stem]

        raise FileNotFoundError(f"Image not found for image_id={image_id}")

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_path = self._get_image_path(row)

        image = Image.open(image_path).convert("RGB")
        label = int(self.labels[idx])

        if self.transform:
            image = self.transform(image)

        return image, label


# ============================================================
# 5. TRANSFORMS
# ============================================================

def get_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(
            brightness=0.10,
            contrast=0.10,
            saturation=0.10,
            hue=0.03
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    val_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return train_tf, val_tf


# ============================================================
# 6. MODEL
# ============================================================

def create_model(num_classes=7):
    model = resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def clean_state_dict(state_dict):
    """
    Handles checkpoints saved as:
        model_state_dict
        state_dict
        direct state dict

    Also removes module. prefix if DataParallel was used.
    """
    cleaned = {}

    for k, v in state_dict.items():
        if k.startswith("module."):
            k = k.replace("module.", "", 1)
        cleaned[k] = v

    return cleaned


def load_checkpoint_if_possible(model, ckpt_path):
    if not ckpt_path.exists():
        print(f"[INFO] No centralized checkpoint found at: {ckpt_path}")
        return model, False

    print(f"[INFO] Loading initialization checkpoint: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu")

    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt:
            state = ckpt["model_state_dict"]
        elif "state_dict" in ckpt:
            state = ckpt["state_dict"]
        else:
            state = ckpt
    else:
        print("[WARNING] Unknown checkpoint format. Skipping checkpoint load.")
        return model, False

    state = clean_state_dict(state)
    model_state = model.state_dict()

    compatible_state = {}
    skipped = []

    for k, v in state.items():
        if k in model_state and model_state[k].shape == v.shape:
            compatible_state[k] = v
        else:
            skipped.append(k)

    model_state.update(compatible_state)
    model.load_state_dict(model_state)

    print(f"[INFO] Loaded {len(compatible_state)} compatible tensors.")
    if skipped:
        print(f"[INFO] Skipped {len(skipped)} incompatible tensors.")

    return model, True


# ============================================================
# 7. BATCHNORM FREEZE
# ============================================================

def freeze_batchnorm_stats(model):
    """
    Keeps BatchNorm running mean/variance fixed.
    This is useful in non-IID FL where each client has different data distribution.
    """
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


# ============================================================
# 8. CONTROL VARIATE HELPERS
# ============================================================

def get_trainable_param_dict(model):
    return {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def zeros_like_param_dict(model):
    return {
        name: torch.zeros_like(param.detach(), device="cpu")
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def tensor_dict_norm(tensor_dict):
    total = 0.0

    for tensor in tensor_dict.values():
        total += torch.sum(tensor.detach().float().cpu() ** 2).item()

    return float(np.sqrt(total))


def add_tensor_dicts(dicts, weights=None):
    """
    Weighted sum of tensor dictionaries.
    """
    result = {}

    if weights is None:
        weights = [1.0 for _ in dicts]

    for key in dicts[0].keys():
        acc = torch.zeros_like(dicts[0][key], device="cpu")

        for d, w in zip(dicts, weights):
            acc += d[key].detach().cpu() * float(w)

        result[key] = acc

    return result


# ============================================================
# 9. LOCAL SCAFFOLD TRAINING
# ============================================================

def local_train_scaffold(
    global_model,
    train_loader,
    criterion,
    server_control,
    client_control,
    local_lr,
    local_epochs,
    weight_decay,
    freeze_bn=True
):
    """
    SCAFFOLD local update:

        gradient correction = grad - c_i + c

    Then client control update:

        c_i_new = c_i - c + (x - y_i) / (K * lr)

    where:
        x = global model before local training
        y_i = client model after local training
        K = number of local optimizer steps
    """
    local_model = copy.deepcopy(global_model).to(DEVICE)
    local_model.train()

    if freeze_bn:
        freeze_batchnorm_stats(local_model)

    optimizer = torch.optim.SGD(
        local_model.parameters(),
        lr=local_lr,
        momentum=0.0,
        weight_decay=weight_decay
    )

    x_params = get_trainable_param_dict(global_model)

    total_loss = 0.0
    total_samples = 0
    num_steps = 0

    for _ in range(local_epochs):
        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = local_model(images)
            loss = criterion(outputs, labels)
            loss.backward()

            # SCAFFOLD gradient correction
            with torch.no_grad():
                for name, param in local_model.named_parameters():
                    if param.requires_grad and param.grad is not None:
                        correction = (
                            server_control[name].to(DEVICE)
                            - client_control[name].to(DEVICE)
                        )
                        param.grad.data += correction

            optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            num_steps += 1

    if num_steps == 0:
        raise RuntimeError("No local training steps happened. Check DataLoader.")

    y_params = get_trainable_param_dict(local_model)

    model_delta = {}
    new_client_control = {}
    delta_client_control = {}

    for name in x_params.keys():
        x = x_params[name].cpu()
        y = y_params[name].cpu()

        # model update: y_i - x
        model_delta[name] = y - x

        # SCAFFOLD control update
        c_old = client_control[name].cpu()
        c_server = server_control[name].cpu()

        c_new = c_old - c_server + (x - y) / (num_steps * local_lr)

        new_client_control[name] = c_new
        delta_client_control[name] = c_new - c_old

    avg_loss = total_loss / max(total_samples, 1)

    return {
        "model_delta": model_delta,
        "new_client_control": new_client_control,
        "delta_client_control": delta_client_control,
        "train_loss": avg_loss,
        "num_samples": total_samples,
        "num_steps": num_steps
    }


# ============================================================
# 10. SERVER AGGREGATION
# ============================================================

def apply_model_delta(global_model, avg_delta, server_lr):
    with torch.no_grad():
        named_params = dict(global_model.named_parameters())

        for name, delta in avg_delta.items():
            named_params[name].data += server_lr * delta.to(named_params[name].device)


def update_server_control(server_control, client_control_deltas):
    """
    Full participation setting:
        c = c + average(delta_c_i)
    """
    num_clients = len(client_control_deltas)

    avg_delta_c = add_tensor_dicts(
        client_control_deltas,
        weights=[1.0 / num_clients for _ in range(num_clients)]
    )

    new_server_control = {}

    for name in server_control.keys():
        new_server_control[name] = server_control[name].cpu() + avg_delta_c[name].cpu()

    return new_server_control


# ============================================================
# 11. EVALUATION
# ============================================================

@torch.no_grad()
def evaluate_model(model, val_loaders, criterion):
    model.eval()
    model.to(DEVICE)

    all_preds = []
    all_labels = []

    total_loss = 0.0
    total_samples = 0

    for loader in val_loaders:
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            preds = torch.argmax(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

    avg_loss = total_loss / max(total_samples, 1)

    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)

    return {
        "val_loss": float(avg_loss),
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "labels": all_labels,
        "preds": all_preds
    }


# ============================================================
# 12. CLASS WEIGHTS
# ============================================================

def compute_class_weights(train_datasets):
    labels = []

    for ds in train_datasets:
        labels.extend(ds.labels.tolist())

    labels = np.array(labels)
    counts = np.bincount(labels, minlength=NUM_CLASSES)

    total = counts.sum()
    weights = np.zeros(NUM_CLASSES, dtype=np.float32)

    for i in range(NUM_CLASSES):
        if counts[i] > 0:
            weights[i] = total / (NUM_CLASSES * counts[i])
        else:
            weights[i] = 0.0

    print("[INFO] Class counts:", counts.tolist())
    print("[INFO] Class weights:", weights.tolist())

    return torch.tensor(weights, dtype=torch.float32)


# ============================================================
# 13. CHECKPOINT SAVE
# ============================================================

def save_checkpoint(
    path,
    model,
    server_control,
    client_controls,
    history,
    config,
    best_metric
):
    torch.save({
        "model_state_dict": model.state_dict(),
        "server_control": server_control,
        "client_controls": client_controls,
        "history": history,
        "config": config,
        "best_metric": best_metric
    }, path)


# ============================================================
# 14. MAIN TRAINING
# ============================================================

def main():
    print("=" * 80)
    print("SCAFFOLD TUNING EXPERIMENT")
    print("=" * 80)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Clients dir : {CLIENTS_DIR}")
    print(f"Device      : {DEVICE}")
    print(f"Experiment  : {EXPERIMENT_NAME}")
    print("=" * 80)

    if not CLIENTS_DIR.exists():
        raise FileNotFoundError(f"Client directory not found: {CLIENTS_DIR}")

    metadata_df = None
    if METADATA_PATH.exists():
        metadata_df = pd.read_csv(METADATA_PATH)
        print(f"[INFO] Loaded metadata: {METADATA_PATH}")
    else:
        print(f"[WARNING] Metadata not found: {METADATA_PATH}")

    image_index = build_image_index(PROJECT_ROOT)

    train_tf, val_tf = get_transforms()

    train_datasets = []
    val_datasets = []
    train_loaders = []
    val_loaders = []

    for client_id in range(1, NUM_CLIENTS + 1):
        train_csv = CLIENTS_DIR / f"client_{client_id}_train.csv"
        val_csv = CLIENTS_DIR / f"client_{client_id}_val.csv"

        if not train_csv.exists():
            raise FileNotFoundError(f"Missing train CSV: {train_csv}")

        if not val_csv.exists():
            raise FileNotFoundError(f"Missing val CSV: {val_csv}")

        train_ds = HAMClientDataset(
            csv_path=train_csv,
            metadata_df=metadata_df,
            image_index=image_index,
            transform=train_tf
        )

        val_ds = HAMClientDataset(
            csv_path=val_csv,
            metadata_df=metadata_df,
            image_index=image_index,
            transform=val_tf
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=torch.cuda.is_available()
        )

        val_loader = DataLoader(
            val_ds,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=torch.cuda.is_available()
        )

        train_datasets.append(train_ds)
        val_datasets.append(val_ds)
        train_loaders.append(train_loader)
        val_loaders.append(val_loader)

        print(
            f"[INFO] Client {client_id}: "
            f"train={len(train_ds)}, val={len(val_ds)}"
        )

    global_model = create_model(NUM_CLASSES)

    loaded_init = False
    if USE_CENTRALIZED_INIT:
        global_model, loaded_init = load_checkpoint_if_possible(global_model, CENTRALIZED_CKPT)

    global_model.to(DEVICE)

    # If centralized checkpoint exists, freezing BN is safer.
    # If no checkpoint exists, BN freeze is less useful.
    FREEZE_BN = bool(loaded_init)

    print(f"[INFO] Freeze BatchNorm stats: {FREEZE_BN}")

    if USE_CLASS_WEIGHTS:
        class_weights = compute_class_weights(train_datasets).to(DEVICE)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()

    server_control = zeros_like_param_dict(global_model)

    client_controls = [
        zeros_like_param_dict(global_model)
        for _ in range(NUM_CLIENTS)
    ]

    config = {
        "experiment_name": EXPERIMENT_NAME,
        "alpha_dir_name": ALPHA_DIR_NAME,
        "num_clients": NUM_CLIENTS,
        "num_classes": NUM_CLASSES,
        "num_rounds": NUM_ROUNDS,
        "local_epochs": LOCAL_EPOCHS,
        "local_lr": LOCAL_LR,
        "server_lr": SERVER_LR,
        "batch_size": BATCH_SIZE,
        "weight_decay": WEIGHT_DECAY,
        "use_class_weights": USE_CLASS_WEIGHTS,
        "use_centralized_init": USE_CENTRALIZED_INIT,
        "centralized_ckpt": str(CENTRALIZED_CKPT),
        "loaded_centralized_init": loaded_init,
        "freeze_batchnorm": FREEZE_BN,
        "label_order": LABEL_ORDER
    }

    with open(RESULT_DIR / "config.json", "w") as f:
        json.dump(config, f, indent=4)

    history = []

    best_macro_f1 = -1.0
    best_round = -1

    for round_idx in range(1, NUM_ROUNDS + 1):
        print("\n" + "-" * 80)
        print(f"ROUND {round_idx}/{NUM_ROUNDS}")
        print("-" * 80)

        client_model_deltas = []
        client_control_deltas = []
        client_train_losses = []
        client_sample_counts = []
        client_step_counts = []

        for client_idx in range(NUM_CLIENTS):
            print(f"[ROUND {round_idx}] Training client {client_idx + 1}/{NUM_CLIENTS}")

            result = local_train_scaffold(
                global_model=global_model,
                train_loader=train_loaders[client_idx],
                criterion=criterion,
                server_control=server_control,
                client_control=client_controls[client_idx],
                local_lr=LOCAL_LR,
                local_epochs=LOCAL_EPOCHS,
                weight_decay=WEIGHT_DECAY,
                freeze_bn=FREEZE_BN
            )

            client_model_deltas.append(result["model_delta"])
            client_control_deltas.append(result["delta_client_control"])

            client_controls[client_idx] = result["new_client_control"]

            client_train_losses.append(result["train_loss"])
            client_sample_counts.append(result["num_samples"])
            client_step_counts.append(result["num_steps"])

            print(
                f"    loss={result['train_loss']:.4f}, "
                f"samples={result['num_samples']}, "
                f"steps={result['num_steps']}"
            )

        total_samples = sum(client_sample_counts)

        aggregation_weights = [
            count / total_samples for count in client_sample_counts
        ]

        avg_model_delta = add_tensor_dicts(
            client_model_deltas,
            weights=aggregation_weights
        )

        apply_model_delta(
            global_model=global_model,
            avg_delta=avg_model_delta,
            server_lr=SERVER_LR
        )

        server_control = update_server_control(
            server_control=server_control,
            client_control_deltas=client_control_deltas
        )

        eval_result = evaluate_model(
            model=global_model,
            val_loaders=val_loaders,
            criterion=criterion
        )

        avg_train_loss = float(np.average(client_train_losses, weights=client_sample_counts))

        update_norm = tensor_dict_norm(avg_model_delta)
        server_control_norm = tensor_dict_norm(server_control)

        client_control_norms = [
            tensor_dict_norm(c)
            for c in client_controls
        ]

        round_record = {
            "round": round_idx,
            "train_loss": avg_train_loss,
            "val_loss": eval_result["val_loss"],
            "accuracy": eval_result["accuracy"],
            "macro_f1": eval_result["macro_f1"],
            "weighted_f1": eval_result["weighted_f1"],
            "global_update_norm": update_norm,
            "server_control_norm": server_control_norm,
            "mean_client_control_norm": float(np.mean(client_control_norms)),
            "max_client_control_norm": float(np.max(client_control_norms)),
            "client_train_losses": [float(x) for x in client_train_losses],
            "client_sample_counts": [int(x) for x in client_sample_counts],
            "client_step_counts": [int(x) for x in client_step_counts]
        }

        history.append(round_record)

        print(
            f"[ROUND {round_idx}] "
            f"train_loss={avg_train_loss:.4f} | "
            f"val_loss={eval_result['val_loss']:.4f} | "
            f"acc={eval_result['accuracy']:.4f} | "
            f"macro_f1={eval_result['macro_f1']:.4f} | "
            f"weighted_f1={eval_result['weighted_f1']:.4f}"
        )

        print(
            f"[CONTROL] "
            f"update_norm={update_norm:.4f} | "
            f"server_c_norm={server_control_norm:.4f} | "
            f"mean_client_c_norm={np.mean(client_control_norms):.4f} | "
            f"max_client_c_norm={np.max(client_control_norms):.4f}"
        )

        # Save history every round
        history_path = RESULT_DIR / f"history_{EXPERIMENT_NAME}.json"
        with open(history_path, "w") as f:
            json.dump(history, f, indent=4)

        # Save last checkpoint
        save_checkpoint(
            path=CKPT_DIR / f"last_{EXPERIMENT_NAME}.pth",
            model=global_model,
            server_control=server_control,
            client_controls=client_controls,
            history=history,
            config=config,
            best_metric=best_macro_f1
        )

        # Save best by macro F1
        if eval_result["macro_f1"] > best_macro_f1:
            best_macro_f1 = eval_result["macro_f1"]
            best_round = round_idx

            save_checkpoint(
                path=CKPT_DIR / f"best_{EXPERIMENT_NAME}.pth",
                model=global_model,
                server_control=server_control,
                client_controls=client_controls,
                history=history,
                config=config,
                best_metric=best_macro_f1
            )

            print(f"[BEST] New best macro_f1={best_macro_f1:.4f} at round {best_round}")

    # Final evaluation and reports
    final_eval = evaluate_model(
        model=global_model,
        val_loaders=val_loaders,
        criterion=criterion
    )

    labels = final_eval["labels"]
    preds = final_eval["preds"]

    report = classification_report(
        labels,
        preds,
        target_names=LABEL_ORDER,
        zero_division=0
    )

    cm = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))

    with open(RESULT_DIR / f"classification_report_{EXPERIMENT_NAME}.txt", "w") as f:
        f.write(report)

    pd.DataFrame(
        cm,
        index=LABEL_ORDER,
        columns=LABEL_ORDER
    ).to_csv(RESULT_DIR / f"confusion_matrix_{EXPERIMENT_NAME}.csv")

    metrics = {
        "best_round": best_round,
        "best_macro_f1": best_macro_f1,
        "final_accuracy": final_eval["accuracy"],
        "final_macro_f1": final_eval["macro_f1"],
        "final_weighted_f1": final_eval["weighted_f1"],
        "final_val_loss": final_eval["val_loss"]
    }

    with open(RESULT_DIR / f"metrics_{EXPERIMENT_NAME}.json", "w") as f:
        json.dump(metrics, f, indent=4)

    summary_text = f"""
Experiment: {EXPERIMENT_NAME}

Alpha split:
{ALPHA_DIR_NAME}

Settings:
NUM_ROUNDS = {NUM_ROUNDS}
LOCAL_EPOCHS = {LOCAL_EPOCHS}
LOCAL_LR = {LOCAL_LR}
SERVER_LR = {SERVER_LR}
BATCH_SIZE = {BATCH_SIZE}
WEIGHT_DECAY = {WEIGHT_DECAY}
USE_CLASS_WEIGHTS = {USE_CLASS_WEIGHTS}
USE_CENTRALIZED_INIT = {USE_CENTRALIZED_INIT}
LOADED_CENTRALIZED_INIT = {loaded_init}
FREEZE_BATCHNORM = {FREEZE_BN}

Best round:
{best_round}

Best macro F1:
{best_macro_f1:.6f}

Final accuracy:
{final_eval["accuracy"]:.6f}

Final macro F1:
{final_eval["macro_f1"]:.6f}

Final weighted F1:
{final_eval["weighted_f1"]:.6f}

Final validation loss:
{final_eval["val_loss"]:.6f}
"""

    with open(RESULT_DIR / f"summary_{EXPERIMENT_NAME}.txt", "w") as f:
        f.write(summary_text)

    print("\n" + "=" * 80)
    print("TRAINING DONE")
    print("=" * 80)
    print(summary_text)
    print("[INFO] Saved results to:", RESULT_DIR)
    print("[INFO] Saved checkpoints to:", CKPT_DIR)


if __name__ == "__main__":
    main()