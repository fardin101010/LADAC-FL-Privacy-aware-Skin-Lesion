import os
import json
import argparse
import torch
import pandas as pd
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import HAM10000Dataset
from model import build_model
from preprocess import get_test_transforms
from metrics import compute_metrics
from utils import load_config, get_device


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def load_class_map(class_map_path="configs/class_map.yaml"):
    import yaml
    with open(class_map_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(obj, path):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def normalize_mode(mode: str) -> str:
    mode = mode.lower().strip()
    alias = {
        "fedavg": "fedavg",
        "quality": "quality",
        "qw": "quality",
        "quality_weighted": "quality",
        "similarity": "similarity",
        "qs": "similarity",
        "quality_similarity": "similarity",
    }
    if mode not in alias:
        raise ValueError("mode must be one of: fedavg, quality, similarity")
    return alias[mode]


def alpha_tag(alpha: float) -> str:
    return str(alpha).replace(".", "_")


def resolve_checkpoint_path(checkpoints_dir: str, mode: str, alpha: float) -> str:
    tag = alpha_tag(alpha)

    candidates = {
        "fedavg": [
            f"best_federated_fedavg_alpha_{tag}.pth",
            f"federated_fedavg_alpha_{tag}.pth",
        ],
        "quality": [
            f"best_federated_quality_alpha_{tag}.pth",
            f"best_federated_quality_weighted_alpha_{tag}.pth",
            f"federated_quality_alpha_{tag}.pth",
        ],
        "similarity": [
            f"best_federated_similarity_alpha_{tag}.pth",
            f"best_federated_quality_similarity_alpha_{tag}.pth",
            f"federated_similarity_alpha_{tag}.pth",
        ],
    }

    for name in candidates[mode]:
        full_path = os.path.join(checkpoints_dir, name)
        if os.path.exists(full_path):
            return full_path

    raise FileNotFoundError(
        f"No checkpoint found for mode={mode}, alpha={alpha}.\n"
        f"Searched in: {checkpoints_dir}\n"
        f"Tried: {candidates[mode]}"
    )


def save_confusion_matrix_csv(conf_mat, label_names, path):
    ensure_dir(os.path.dirname(path))
    df_cm = pd.DataFrame(conf_mat, index=label_names, columns=label_names)
    df_cm.to_csv(path, encoding="utf-8")


def save_classification_report_txt(report, path):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        if isinstance(report, dict):
            f.write(json.dumps(report, indent=2, ensure_ascii=False))
        else:
            f.write(str(report))


def main():
    parser = argparse.ArgumentParser(description="Evaluate federated model on global test set")
    parser.add_argument(
        "mode",
        type=str,
        help="fedavg | quality | similarity"
    )
    parser.add_argument(
        "--alpha",
        type=float,
        required=True,
        help="Dirichlet alpha: 0.1, 0.5, 1.0"
    )
    args = parser.parse_args()

    cfg = load_config()
    device = get_device()

    mode = normalize_mode(args.mode)
    alpha = args.alpha
    tag = alpha_tag(alpha)

    class_map = load_class_map("configs/class_map.yaml")
    label_names = [k for k, v in sorted(class_map.items(), key=lambda x: x[1])]

    checkpoints_dir = cfg["paths"]["checkpoints"]
    results_root = cfg["paths"]["results"]

    ckpt_path = resolve_checkpoint_path(checkpoints_dir, mode, alpha)

    eval_dir = os.path.join(results_root, "evaluation", mode, f"alpha_{tag}")
    ensure_dir(eval_dir)

    metrics_json_path = os.path.join(eval_dir, f"metrics_{mode}_alpha_{tag}.json")
    report_txt_path = os.path.join(eval_dir, f"classification_report_{mode}_alpha_{tag}.txt")
    cm_csv_path = os.path.join(eval_dir, f"confusion_matrix_{mode}_alpha_{tag}.csv")
    preds_csv_path = os.path.join(eval_dir, f"predictions_{mode}_alpha_{tag}.csv")

    print(f"Mode           : {mode}")
    print(f"Alpha          : {alpha}")
    print(f"Checkpoint     : {ckpt_path}")
    print(f"Results folder : {eval_dir}")

    test_csv = cfg["paths"]["test_csv"]
    batch_size = cfg["training"]["batch_size"]
    model_name = cfg["training"]["model_name"]
    num_classes = cfg["data"]["num_classes"]
    image_size = cfg["data"]["image_size"]

    test_dataset = HAM10000Dataset(
        test_csv,
        transform=get_test_transforms(image_size)
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    model = build_model(model_name, num_classes).to(device)
    state_dict = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    y_true, y_pred = [], []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc=f"Evaluate {mode} alpha={alpha}"):
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()

            y_pred.extend(preds.tolist())
            y_true.extend(labels.numpy().tolist())

    metrics = compute_metrics(y_true, y_pred, label_names=label_names)

    # save raw metrics json
    save_json(metrics, metrics_json_path)

    # save classification report
    if "classification_report" in metrics:
        save_classification_report_txt(metrics["classification_report"], report_txt_path)

    # save confusion matrix
    if "confusion_matrix" in metrics:
        save_confusion_matrix_csv(metrics["confusion_matrix"], label_names, cm_csv_path)

    # save prediction pairs
    pred_df = pd.DataFrame({
        "y_true": y_true,
        "y_pred": y_pred,
        "true_label": [label_names[i] for i in y_true],
        "pred_label": [label_names[i] for i in y_pred],
    })
    pred_df.to_csv(preds_csv_path, index=False, encoding="utf-8")

    print("\n========== FINAL EVALUATION ==========")
    print(f"Mode  : {mode}")
    print(f"Alpha : {alpha}")

    for key, value in metrics.items():
        if key not in ["confusion_matrix", "classification_report"]:
            print(f"{key}: {value}")

    print("\nSaved files:")
    print(metrics_json_path)
    print(report_txt_path)
    print(cm_csv_path)
    print(preds_csv_path)


if __name__ == "__main__":
    main()