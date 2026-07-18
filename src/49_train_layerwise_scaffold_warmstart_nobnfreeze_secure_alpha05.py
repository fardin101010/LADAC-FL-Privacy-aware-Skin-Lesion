"""
Layer-wise Adaptive SCAFFOLD, WARM-START but BN-UNFROZEN, alpha_0_5.

Run:
    cd /d E:\\Thesis\\skin_fl_q1_v2
    python src\\52_train_layerwise_scaffold_warmstart_nobnfreeze_secure_alpha05.py

Same as 46 (warm start from centralized checkpoint, same DP + encryption
pipeline, same layer-wise adaptive SCAFFOLD correction), with ONE change:

    FREEZE_BATCHNORM IS FORCED OFF.

In 46, BatchNorm running statistics were frozen after warm start, which
neutralized most of the non-IID effect (each client used the SAME fixed
normalization statistics, learned from centralized/IID-like data). Here,
BN statistics are allowed to update per round from each client's own
(non-IID) local data distribution, so non-IID heterogeneity stays
partially live during training -- while keeping the fast, stable
convergence that warm-start provides (unlike full cold-start, which
needs far more rounds to reach usable accuracy).

This is a middle ground:
    - faster / lower-risk than cold-start (46's ~10-round convergence
      speed is preserved, since the backbone still starts warm)
    - more honest about non-IID than 46 (BN can no longer paper over
      client heterogeneity)
"""

import argparse
import hashlib
import importlib.util
import json
import os
import random
import statistics
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix


# ============================================================
# Load your already-working tuned SCAFFOLD code
# ============================================================

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

BASE_SCRIPT = SRC_DIR / "40_train_scaffold_tuned_alpha05.py"

if not BASE_SCRIPT.exists():
    raise FileNotFoundError(
        f"Base script not found: {BASE_SCRIPT}\n"
        "Keep src\\40_train_scaffold_tuned_alpha05.py in the src folder."
    )

spec = importlib.util.spec_from_file_location("scaffold_tuned_base", BASE_SCRIPT)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

DEVICE = base.DEVICE
LABEL_ORDER = base.LABEL_ORDER
NUM_CLASSES = base.NUM_CLASSES
NUM_CLIENTS = base.NUM_CLIENTS


# ============================================================
# Basic helpers (identical to 43)
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config():
    config_path = PROJECT_ROOT / "configs" / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"config.yaml not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def alpha_short(alpha_tag):
    mapping = {"0_1": "01", "0_5": "05", "1_0": "10"}
    return mapping[alpha_tag]


def safe_float_name(x):
    return str(x).replace(".", "p").replace("-", "m")


def tensor_dict_norm(tensor_dict):
    total = 0.0
    for tensor in tensor_dict.values():
        total += torch.sum(tensor.detach().float().cpu() ** 2).item()
    return float(np.sqrt(max(total, 0.0)))


def add_tensor_dicts(dicts, weights):
    result = {}
    for key in dicts[0].keys():
        acc = torch.zeros_like(dicts[0][key], device="cpu")
        for d, w in zip(dicts, weights):
            acc += d[key].detach().cpu() * float(w)
        result[key] = acc
    return result


# ============================================================
# DP functions (identical to 43)
# ============================================================

def clip_tensor_dict(tensor_dict, clip_norm):
    """Global L2 clipping for one client's full model update."""
    raw_norm = tensor_dict_norm(tensor_dict)
    clip_coef = min(1.0, float(clip_norm) / (raw_norm + 1e-12))

    clipped = {}
    for key, tensor in tensor_dict.items():
        clipped[key] = tensor.detach().cpu().clone() * clip_coef

    return clipped, raw_norm, clip_coef


def add_dp_noise(tensor_dict, noise_std):
    """Adds Gaussian noise to model delta tensors."""
    noised = {}
    for key, tensor in tensor_dict.items():
        t = tensor.detach().cpu().clone()
        if noise_std > 0 and torch.is_floating_point(t):
            t = t + torch.randn_like(t) * float(noise_std)
        noised[key] = t
    return noised


# ============================================================
# Lightweight encrypted transport simulation (identical to 43)
# ============================================================

def make_key():
    return os.urandom(32)


def make_mask_seed(key, round_idx, client_id, tensor_name, payload_name):
    text = f"{round_idx}_{client_id}_{tensor_name}_{payload_name}".encode("utf-8")
    digest = hashlib.sha256(key + text).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)


def encrypted_transport_roundtrip(tensor_dict, key, round_idx, client_id, payload_name):
    recovered = {}
    plain_norm_sq = 0.0
    cipher_norm_sq = 0.0
    mask_norm_sq = 0.0

    for name, tensor in tensor_dict.items():
        t = tensor.detach().cpu().clone()

        seed = make_mask_seed(key, round_idx, client_id, name, payload_name)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)

        mask = torch.randn(t.shape, dtype=t.dtype, device="cpu", generator=generator) * 0.001

        encrypted = t + mask
        decrypted = encrypted - mask
        recovered[name] = decrypted

        plain_norm_sq += torch.sum(t.float() ** 2).item()
        cipher_norm_sq += torch.sum(encrypted.float() ** 2).item()
        mask_norm_sq += torch.sum(mask.float() ** 2).item()

    meta = {
        "payload_name": payload_name,
        "encrypted": True,
        "encryption_type": "secure_aggregation_style_additive_mask_simulation",
        "plain_norm": float(np.sqrt(max(plain_norm_sq, 0.0))),
        "cipher_norm": float(np.sqrt(max(cipher_norm_sq, 0.0))),
        "mask_norm": float(np.sqrt(max(mask_norm_sq, 0.0))),
        "num_tensors": len(tensor_dict),
    }
    return recovered, meta


# ============================================================
# NEW: Layer-wise Adaptive SCAFFOLD (LA-SCAFFOLD) helpers
# ============================================================

BETA_MIN = 0.5
BETA_MAX = 1.5
BETA_SENSITIVITY = 0.5


def get_layer_group(param_name):
    """Top-level module name as layer group. For torchvision resnet18
    (see model.py -> get_resnet18): conv1, bn1, layer1, layer2, layer3,
    layer4, fc."""
    return param_name.split(".")[0]


def build_layer_group_map(model):
    return {name: get_layer_group(name) for name, _ in model.named_parameters()}


def init_layer_betas(group_map):
    return {g: 1.0 for g in sorted(set(group_map.values()))}


def compute_group_variance(raw_model_deltas, group_map):
    """raw_model_deltas: list of per-client model_delta dicts (y_i - x),
    BEFORE clipping/noising. For each layer group, compute the variance
    across clients of that group's update L2 norm -> heterogeneity
    signal used to set next round's correction strength."""
    group_norms = {}

    for delta in raw_model_deltas:
        per_group_sq = {}
        for name, tensor in delta.items():
            group = group_map.get(name)
            if group is None:
                continue
            per_group_sq[group] = per_group_sq.get(group, 0.0) + torch.sum(
                tensor.detach().float().cpu() ** 2
            ).item()

        for group, sq in per_group_sq.items():
            group_norms.setdefault(group, []).append(float(np.sqrt(max(sq, 1e-12))))

    group_variance = {}
    for group, norms in group_norms.items():
        group_variance[group] = float(statistics.pvariance(norms)) if len(norms) > 1 else 0.0

    return group_variance


def update_layer_betas(group_variance, beta_min=BETA_MIN, beta_max=BETA_MAX, sensitivity=BETA_SENSITIVITY):
    values = list(group_variance.values())
    mean_var = max(statistics.mean(values), 1e-12) if values else 1e-12

    new_betas = {}
    for group, var in group_variance.items():
        ratio = var / mean_var
        raw_beta = 1.0 + sensitivity * (ratio - 1.0)
        new_betas[group] = float(min(beta_max, max(beta_min, raw_beta)))

    return new_betas


def local_train_layerwise_scaffold(
    global_model,
    train_loader,
    criterion,
    server_control,
    client_control,
    local_lr,
    local_epochs,
    weight_decay,
    layer_betas,
    freeze_bn=True,
):
    """Identical to base.local_train_scaffold, EXCEPT the SCAFFOLD
    gradient correction is scaled per layer-group by layer_betas:

        correction = beta_g * (server_control - client_control)

    instead of vanilla SCAFFOLD's uniform (server_control - client_control)."""
    import copy as _copy

    local_model = _copy.deepcopy(global_model).to(DEVICE)
    local_model.train()

    if freeze_bn:
        base.freeze_batchnorm_stats(local_model)

    optimizer = torch.optim.SGD(
        local_model.parameters(), lr=local_lr, momentum=0.0, weight_decay=weight_decay
    )

    x_params = base.get_trainable_param_dict(global_model)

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

            with torch.no_grad():
                for name, param in local_model.named_parameters():
                    if param.requires_grad and param.grad is not None:
                        beta = layer_betas.get(get_layer_group(name), 1.0)
                        correction = beta * (
                            server_control[name].to(DEVICE) - client_control[name].to(DEVICE)
                        )
                        param.grad.data += correction

            optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            num_steps += 1

    if num_steps == 0:
        raise RuntimeError("No local training steps happened. Check DataLoader.")

    y_params = base.get_trainable_param_dict(local_model)

    model_delta = {}
    new_client_control = {}
    delta_client_control = {}

    for name in x_params.keys():
        x = x_params[name].cpu()
        y = y_params[name].cpu()

        model_delta[name] = y - x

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
        "num_steps": num_steps,
    }


# ============================================================
# Main training function
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--alpha", type=str, default="0_5", choices=["0_1", "0_5", "1_0"])
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local_epochs", type=int, default=1)
    parser.add_argument("--local_lr", type=float, default=1e-4)
    parser.add_argument("--server_lr", type=float, default=1.0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--weight_decay", type=float, default=1e-4)

    parser.add_argument("--dp_clip_norm", type=float, default=0.05)
    parser.add_argument("--dp_noise_multiplier", type=float, default=0.0001)

    parser.add_argument("--use_config_dp", action="store_true")
    parser.add_argument("--disable_dp_noise", action="store_true")

    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    set_seed(args.seed)

    cfg = load_config()
    privacy_cfg = cfg.get("privacy", {})

    config_dp_enabled = bool(privacy_cfg.get("enabled", True))
    config_clip = float(privacy_cfg.get("dp_clip_norm", 50.0))
    config_noise = float(privacy_cfg.get("dp_noise_multiplier", 0.0001))

    if args.use_config_dp:
        dp_clip_norm = config_clip
        dp_noise_multiplier = config_noise
    else:
        dp_clip_norm = args.dp_clip_norm
        dp_noise_multiplier = args.dp_noise_multiplier

    dp_enabled = config_dp_enabled and not args.disable_dp_noise
    dp_noise_std = dp_clip_norm * dp_noise_multiplier if dp_enabled else 0.0

    alpha_tag = args.alpha
    alpha_dir = f"alpha_{alpha_tag}"
    alpha_code = alpha_short(alpha_tag)

    experiment_name = (
        f"layerwise_scaffold_warmstart_nobnfreeze_secure_alpha{alpha_code}"
        f"_lr1e-4_ep1"
        f"_dpclip{safe_float_name(dp_clip_norm)}"
        f"_noise{safe_float_name(dp_noise_multiplier)}"
        f"_enc"
    )

    clients_dir = PROJECT_ROOT / "data" / "clients_5" / alpha_dir
    metadata_path = PROJECT_ROOT / "data" / "metadata" / "HAM10000_metadata_clean.csv"

    result_dir = PROJECT_ROOT / "outputs" / "results" / experiment_name
    ckpt_dir = PROJECT_ROOT / "outputs" / "checkpoints" / experiment_name

    result_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 90)
    print("LAYER-WISE ADAPTIVE SCAFFOLD -- WARM START, BN NOT FROZEN")
    print("=" * 90)
    print(f"Project root       : {PROJECT_ROOT}")
    print(f"Alpha              : {alpha_dir}")
    print(f"Clients dir        : {clients_dir}")
    print(f"Experiment         : {experiment_name}")
    print(f"Device             : {DEVICE}")
    print("-" * 90)
    print("This run DP:")
    print(f"  dp enabled        : {dp_enabled}")
    print(f"  dp clip norm      : {dp_clip_norm}")
    print(f"  dp noise mult     : {dp_noise_multiplier}")
    print(f"  dp noise std      : {dp_noise_std}")
    print("=" * 90)

    if not clients_dir.exists():
        raise FileNotFoundError(f"Client folder not found: {clients_dir}")

    metadata_df = pd.read_csv(metadata_path)
    image_index = base.build_image_index(PROJECT_ROOT)

    train_tf, val_tf = base.get_transforms()

    train_datasets, val_datasets, train_loaders, val_loaders = [], [], [], []

    for client_id in range(1, NUM_CLIENTS + 1):
        train_csv = clients_dir / f"client_{client_id}_train.csv"
        val_csv = clients_dir / f"client_{client_id}_val.csv"

        train_ds = base.HAMClientDataset(train_csv, metadata_df, image_index, transform=train_tf)
        val_ds = base.HAMClientDataset(val_csv, metadata_df, image_index, transform=val_tf)

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                   num_workers=0, pin_memory=torch.cuda.is_available())
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                                 num_workers=0, pin_memory=torch.cuda.is_available())

        train_datasets.append(train_ds)
        val_datasets.append(val_ds)
        train_loaders.append(train_loader)
        val_loaders.append(val_loader)

        print(f"[INFO] Client {client_id}: train={len(train_ds)}, val={len(val_ds)}")

    model = base.create_model(NUM_CLASSES)

    central_ckpt = PROJECT_ROOT / "outputs" / "checkpoints" / "best_resnet18_centralized_acc.pth"
    model, loaded_init = base.load_checkpoint_if_possible(model, central_ckpt)
    model.to(DEVICE)

    freeze_bn = False  # forced off: BN stats stay live so non-IID effect is not masked
    print(f"[INFO] Loaded centralized checkpoint: {loaded_init}")
    print(f"[INFO] Freeze BatchNorm: {freeze_bn} (forced off on purpose)")

    class_weights = base.compute_class_weights(train_datasets).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    server_control = base.zeros_like_param_dict(model)
    client_controls = [base.zeros_like_param_dict(model) for _ in range(NUM_CLIENTS)]

    group_map = build_layer_group_map(model)
    layer_betas = init_layer_betas(group_map)
    print(f"[INFO] Layer groups: {sorted(layer_betas.keys())}")

    encryption_key = make_key()

    run_config = {
        "experiment_name": experiment_name,
        "method": "layerwise_scaffold_warmstart_nobnfreeze_secure",
        "alpha_dir": alpha_dir,
        "rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "local_lr": args.local_lr,
        "server_lr": args.server_lr,
        "batch_size": args.batch_size,
        "weight_decay": args.weight_decay,
        "use_class_weights": True,
        "use_centralized_init": True,
        "loaded_centralized_init": loaded_init,
        "freeze_batchnorm": freeze_bn,
        "dp_enabled": dp_enabled,
        "dp_clip_norm": dp_clip_norm,
        "dp_noise_multiplier": dp_noise_multiplier,
        "dp_noise_std": dp_noise_std,
        "encryption_enabled": True,
        "encryption_type": "secure_aggregation_style_additive_mask_simulation",
        "dp_applied_to": "model_delta_only",
        "control_variate_delta": "encrypted_but_not_noised",
        "layer_groups": sorted(layer_betas.keys()),
        "layer_beta_init": layer_betas,
        "layer_beta_min": BETA_MIN,
        "layer_beta_max": BETA_MAX,
        "layer_beta_sensitivity": BETA_SENSITIVITY,
        "label_order": LABEL_ORDER,
    }
    save_json(run_config, result_dir / "config_used.json")

    history = []
    proof_records = []
    beta_history = []

    best_macro_f1 = -1.0
    best_round = -1

    for round_idx in range(1, args.rounds + 1):
        print("\n" + "-" * 90)
        print(f"ROUND {round_idx}/{args.rounds}")
        print(f"Layer betas this round: {layer_betas}")
        print("-" * 90)

        secure_model_deltas = []
        secure_control_deltas = []
        raw_model_deltas_for_beta = []

        client_losses, client_samples, client_steps = [], [], []
        round_proofs = []

        for client_idx in range(NUM_CLIENTS):
            client_id = client_idx + 1
            print(f"[ROUND {round_idx}] Client {client_id}/{NUM_CLIENTS}")

            local_result = local_train_layerwise_scaffold(
                global_model=model,
                train_loader=train_loaders[client_idx],
                criterion=criterion,
                server_control=server_control,
                client_control=client_controls[client_idx],
                local_lr=args.local_lr,
                local_epochs=args.local_epochs,
                weight_decay=args.weight_decay,
                layer_betas=layer_betas,
                freeze_bn=freeze_bn,
            )

            raw_model_delta = local_result["model_delta"]
            raw_control_delta = local_result["delta_client_control"]
            raw_model_deltas_for_beta.append(raw_model_delta)

            clipped_model_delta, raw_norm, clip_coef = clip_tensor_dict(raw_model_delta, dp_clip_norm)
            noised_model_delta = add_dp_noise(clipped_model_delta, dp_noise_std)
            noised_norm = tensor_dict_norm(noised_model_delta)

            decrypted_model_delta, model_enc_meta = encrypted_transport_roundtrip(
                noised_model_delta, encryption_key, round_idx, client_id,
                payload_name="dp_noisy_model_delta",
            )
            decrypted_control_delta, control_enc_meta = encrypted_transport_roundtrip(
                raw_control_delta, encryption_key, round_idx, client_id,
                payload_name="control_delta_no_noise",
            )

            secure_model_deltas.append(decrypted_model_delta)
            secure_control_deltas.append(decrypted_control_delta)

            client_controls[client_idx] = local_result["new_client_control"]

            client_losses.append(local_result["train_loss"])
            client_samples.append(local_result["num_samples"])
            client_steps.append(local_result["num_steps"])

            proof = {
                "round": round_idx,
                "client_id": client_id,
                "num_samples": int(local_result["num_samples"]),
                "num_steps": int(local_result["num_steps"]),
                "train_loss": float(local_result["train_loss"]),
                "raw_model_delta_norm": float(raw_norm),
                "dp_clip_norm": float(dp_clip_norm),
                "dp_clip_coef": float(clip_coef),
                "dp_noise_multiplier": float(dp_noise_multiplier),
                "dp_noise_std": float(dp_noise_std),
                "noised_model_delta_norm": float(noised_norm),
                "control_delta_norm": float(tensor_dict_norm(raw_control_delta)),
                "layer_betas_used": layer_betas,
                "model_encryption": model_enc_meta,
                "control_encryption": control_enc_meta,
            }
            round_proofs.append(proof)

            print(
                f"    loss={local_result['train_loss']:.4f}, samples={local_result['num_samples']}, "
                f"raw_norm={raw_norm:.6f}, clip_coef={clip_coef:.4f}, "
                f"noise_std={dp_noise_std:.8f}, noised_norm={noised_norm:.6f}"
            )

        total_samples = sum(client_samples)
        weights = [s / total_samples for s in client_samples]

        avg_model_delta = add_tensor_dicts(secure_model_deltas, weights)

        base.apply_model_delta(global_model=model, avg_delta=avg_model_delta, server_lr=args.server_lr)

        server_control = base.update_server_control(
            server_control=server_control, client_control_deltas=secure_control_deltas
        )

        # ---- Update layer betas for NEXT round from THIS round's raw
        # (pre-DP) cross-client update variance per layer group ----
        group_variance = compute_group_variance(raw_model_deltas_for_beta, group_map)
        layer_betas = update_layer_betas(group_variance)
        beta_history.append({"round": round_idx, "group_variance": group_variance, "layer_betas_next_round": layer_betas})

        eval_result = base.evaluate_model(model=model, val_loaders=val_loaders, criterion=criterion)

        avg_train_loss = float(np.average(client_losses, weights=client_samples))

        client_control_norms = [tensor_dict_norm(c) for c in client_controls]
        unique_pred_classes = int(len(set(eval_result["preds"])))
        collapsed = bool(unique_pred_classes <= 1)

        round_record = {
            "round": round_idx,
            "train_loss": avg_train_loss,
            "val_loss": float(eval_result["val_loss"]),
            "accuracy": float(eval_result["accuracy"]),
            "macro_f1": float(eval_result["macro_f1"]),
            "weighted_f1": float(eval_result["weighted_f1"]),
            "unique_predicted_classes": unique_pred_classes,
            "collapsed_prediction": collapsed,
            "avg_model_delta_norm_after_dp": float(tensor_dict_norm(avg_model_delta)),
            "server_control_norm": float(tensor_dict_norm(server_control)),
            "mean_client_control_norm": float(np.mean(client_control_norms)),
            "max_client_control_norm": float(np.max(client_control_norms)),
            "client_train_losses": [float(x) for x in client_losses],
            "client_sample_counts": [int(x) for x in client_samples],
            "client_step_counts": [int(x) for x in client_steps],
            "mean_raw_delta_norm": float(np.mean([p["raw_model_delta_norm"] for p in round_proofs])),
            "mean_clip_coef": float(np.mean([p["dp_clip_coef"] for p in round_proofs])),
            "mean_noised_delta_norm": float(np.mean([p["noised_model_delta_norm"] for p in round_proofs])),
            "layer_betas_used_this_round": beta_history[-1]["group_variance"] and layer_betas,
        }

        history.append(round_record)
        proof_records.append({"round": round_idx, "clients": round_proofs})

        save_json(history, result_dir / f"history_{experiment_name}.json")
        save_json(proof_records, result_dir / f"proof_model_updates_{experiment_name}.json")
        save_json(beta_history, result_dir / f"layer_beta_history_{experiment_name}.json")

        print(
            f"[ROUND {round_idx}] loss={avg_train_loss:.4f} | val_loss={eval_result['val_loss']:.4f} | "
            f"acc={eval_result['accuracy']:.4f} | macro_f1={eval_result['macro_f1']:.4f} | "
            f"weighted_f1={eval_result['weighted_f1']:.4f} | classes={unique_pred_classes} | collapsed={collapsed}"
        )

        base.save_checkpoint(
            path=ckpt_dir / f"last_{experiment_name}.pth",
            model=model, server_control=server_control, client_controls=client_controls,
            history=history, config=run_config, best_metric=best_macro_f1,
        )

        if eval_result["macro_f1"] > best_macro_f1 and not collapsed:
            best_macro_f1 = float(eval_result["macro_f1"])
            best_round = round_idx

            base.save_checkpoint(
                path=ckpt_dir / f"best_{experiment_name}.pth",
                model=model, server_control=server_control, client_controls=client_controls,
                history=history, config=run_config, best_metric=best_macro_f1,
            )
            print(f"[BEST] New best macro_f1={best_macro_f1:.6f} at round {best_round}")

    final_eval = base.evaluate_model(model=model, val_loaders=val_loaders, criterion=criterion)

    y_true = final_eval["labels"]
    y_pred = final_eval["preds"]

    report = classification_report(y_true, y_pred, target_names=LABEL_ORDER, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))

    with open(result_dir / f"classification_report_{experiment_name}.txt", "w", encoding="utf-8") as f:
        f.write(report)

    pd.DataFrame(cm, index=LABEL_ORDER, columns=LABEL_ORDER).to_csv(
        result_dir / f"confusion_matrix_{experiment_name}.csv"
    )

    metrics = {
        "best_round": int(best_round),
        "best_macro_f1": float(best_macro_f1),
        "final_accuracy": float(final_eval["accuracy"]),
        "final_macro_f1": float(final_eval["macro_f1"]),
        "final_weighted_f1": float(final_eval["weighted_f1"]),
        "final_val_loss": float(final_eval["val_loss"]),
        "unique_predicted_classes": int(len(set(y_pred))),
        "collapsed_prediction": bool(len(set(y_pred)) <= 1),
        "dp_enabled": bool(dp_enabled),
        "dp_clip_norm": float(dp_clip_norm),
        "dp_noise_multiplier": float(dp_noise_multiplier),
        "dp_noise_std": float(dp_noise_std),
        "encryption_enabled": True,
        "encryption_type": "secure_aggregation_style_additive_mask_simulation",
        "dp_applied_to": "model_delta_only",
        "control_variate_delta": "encrypted_but_not_noised",
        "method": "layerwise_scaffold_warmstart_nobnfreeze_secure",
        "final_layer_betas": layer_betas,
    }
    save_json(metrics, result_dir / f"metrics_{experiment_name}.json")

    summary_text = f"""
Experiment: {experiment_name}

Alpha split:
{alpha_dir}

Settings:
NUM_ROUNDS = {args.rounds}
LOCAL_EPOCHS = {args.local_epochs}
LOCAL_LR = {args.local_lr}
SERVER_LR = {args.server_lr}
BATCH_SIZE = {args.batch_size}
WEIGHT_DECAY = {args.weight_decay}
USE_CLASS_WEIGHTS = True
USE_CENTRALIZED_INIT = True
LOADED_CENTRALIZED_INIT = {loaded_init}
FREEZE_BATCHNORM = {freeze_bn}

Method:
LAYER-WISE ADAPTIVE SCAFFOLD (LA-SCAFFOLD)
Layer groups: {sorted(layer_betas.keys())}
Final layer betas: {layer_betas}

Security:
DP_ENABLED = {dp_enabled}
DP_CLIP_NORM = {dp_clip_norm}
DP_NOISE_MULTIPLIER = {dp_noise_multiplier}
DP_NOISE_STD = {dp_noise_std}
ENCRYPTION_ENABLED = True
ENCRYPTION_TYPE = secure_aggregation_style_additive_mask_simulation
DP_APPLIED_TO = model_delta_only
CONTROL_VARIATE_DELTA = encrypted_but_not_noised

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

Unique predicted classes:
{len(set(y_pred))}

Collapsed prediction:
{len(set(y_pred)) <= 1}
"""

    with open(result_dir / f"summary_{experiment_name}.txt", "w", encoding="utf-8") as f:
        f.write(summary_text)

    print("\n" + "=" * 90)
    print("LAYER-WISE SCAFFOLD (WARM-START, BN-UNFROZEN) TRAINING DONE")
    print("=" * 90)
    print(summary_text)
    print("[INFO] Results saved to:", result_dir)
    print("[INFO] Checkpoints saved to:", ckpt_dir)


if __name__ == "__main__":
    main()
