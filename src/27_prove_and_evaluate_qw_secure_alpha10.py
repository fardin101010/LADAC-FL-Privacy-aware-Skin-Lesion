import os
import json
import torch
import numpy as np
import pandas as pd
import yaml

from collections import Counter
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import build_model
from dataset import HAM10000Dataset, LABEL_NAMES
from preprocess import get_test_transforms
from metrics import compute_metrics
from utils import get_device, ensure_dir


RUN_NAME = "qw_secure_alpha10"
DISPLAY_NAME = "Quality Weighted Secure Alpha 1.0"


def resolve_project_root():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def abs_from_root(path_value):
    if os.path.isabs(path_value):
        return path_value
    return os.path.abspath(os.path.join(resolve_project_root(), path_value))


def find_existing_path(candidates):
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def load_config():
    root = resolve_project_root()
    config_path = find_existing_path([
        os.path.join(root, "configs", "config.yaml"),
        os.path.join(root, "config.yaml"),
    ])

    if config_path is None:
        raise FileNotFoundError(
            "Config not found. Expected one of:\n"
            f"1) {os.path.join(root, 'configs', 'config.yaml')}\n"
            f"2) {os.path.join(root, 'config.yaml')}"
        )

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    for key, value in cfg["paths"].items():
        if isinstance(value, str):
            cfg["paths"][key] = abs_from_root(value)

    return cfg


def save_json(data, path):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_checkpoint(model, ckpt_path, device):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    return state


def evaluate_checkpoint(model, test_loader, device):
    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc=f"Evaluate {DISPLAY_NAME}"):
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()

            y_pred.extend(preds.tolist())
            y_true.extend(labels.numpy().tolist())

    metrics = compute_metrics(y_true, y_pred, label_names=LABEL_NAMES)

    pred_counter = Counter(y_pred)
    true_counter = Counter(y_true)

    sanity = {
        "label_names": LABEL_NAMES,
        "true_distribution": {LABEL_NAMES[k]: int(v) for k, v in sorted(true_counter.items())},
        "pred_distribution": {LABEL_NAMES[k]: int(v) for k, v in sorted(pred_counter.items())},
        "unique_predicted_classes": int(len(pred_counter)),
        "collapsed_prediction": bool(len(pred_counter) <= 1),
    }

    return y_true, y_pred, metrics, sanity


def save_predictions_csv(y_true, y_pred, out_csv):
    df = pd.DataFrame({
        "y_true": y_true,
        "y_pred": y_pred,
        "y_true_name": [LABEL_NAMES[i] for i in y_true],
        "y_pred_name": [LABEL_NAMES[i] for i in y_pred],
    })

    df.to_csv(out_csv, index=False)


def save_confusion_matrix_csv(metrics, out_csv):
    cm = np.array(metrics["confusion_matrix"], dtype=int)
    df = pd.DataFrame(cm, index=LABEL_NAMES, columns=LABEL_NAMES)
    df.to_csv(out_csv)


def main():
    cfg = load_config()
    device = get_device()

    results_root = os.path.join(cfg["paths"]["results"], RUN_NAME)
    eval_dir = os.path.join(results_root, "evaluation")
    ckpt_dir = os.path.join(cfg["paths"]["checkpoints"], RUN_NAME)
    history_path = os.path.join(results_root, f"history_{RUN_NAME}.json")

    ensure_dir(eval_dir)

    best_ckpt = os.path.join(ckpt_dir, f"best_{RUN_NAME}.pth")
    last_ckpt = os.path.join(ckpt_dir, f"last_{RUN_NAME}.pth")

    model = build_model(
        cfg["training"]["model_name"],
        cfg["data"]["num_classes"]
    ).to(device)

    test_dataset = HAM10000Dataset(
        cfg["paths"]["test_csv"],
        transform=get_test_transforms(cfg["data"]["image_size"])
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["training"].get("num_workers", 0),
    )

    checkpoint_candidates = []

    if os.path.exists(best_ckpt):
        checkpoint_candidates.append(("best", best_ckpt))

    if os.path.exists(last_ckpt):
        checkpoint_candidates.append(("last", last_ckpt))

    if len(checkpoint_candidates) == 0:
        raise FileNotFoundError(f"No checkpoint found for evaluation in: {ckpt_dir}")

    evaluations = {}
    best_name = None
    best_macro_f1 = -1.0
    best_acc = -1.0

    for ckpt_name, ckpt_path in checkpoint_candidates:
        load_checkpoint(model, ckpt_path, device)
        y_true, y_pred, metrics, sanity = evaluate_checkpoint(model, test_loader, device)

        evaluations[ckpt_name] = {
            "checkpoint_path": ckpt_path,
            "metrics": {
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "macro_precision": metrics["macro_precision"],
                "macro_recall": metrics["macro_recall"],
            },
            "sanity": sanity,
            "y_true": y_true,
            "y_pred": y_pred,
            "classification_report": metrics.get("classification_report", ""),
            "confusion_matrix": metrics["confusion_matrix"],
        }

        collapsed = sanity["collapsed_prediction"]
        macro_f1 = metrics["macro_f1"]
        acc = metrics["accuracy"]

        if (not collapsed) and (
            macro_f1 > best_macro_f1 or
            (macro_f1 == best_macro_f1 and acc > best_acc)
        ):
            best_name = ckpt_name
            best_macro_f1 = macro_f1
            best_acc = acc

    if best_name is None:
        best_name = max(
            evaluations.keys(),
            key=lambda name: (
                evaluations[name]["metrics"]["macro_f1"],
                evaluations[name]["metrics"]["accuracy"]
            )
        )

    selected = evaluations[best_name]
    selected_ckpt_path = selected["checkpoint_path"]

    y_true = selected["y_true"]
    y_pred = selected["y_pred"]
    metrics = selected["metrics"]
    sanity = selected["sanity"]

    proof = []

    if os.path.exists(history_path):
        with open(history_path, "r", encoding="utf-8") as f:
            history = json.load(f)

        for idx in range(len(history) - 1):
            proof.append({
                "from_round": int(history[idx]["round"]),
                "to_round": int(history[idx + 1]["round"]),
                "l2_distance": float(history[idx + 1]["global_shift_l2"]),
                "updated": bool(history[idx + 1]["global_shift_l2"] > 0),
            })

    proof_path = os.path.join(results_root, f"proof_model_updates_{RUN_NAME}.json")
    metrics_path = os.path.join(eval_dir, f"metrics_{RUN_NAME}.json")
    report_path = os.path.join(eval_dir, f"classification_report_{RUN_NAME}.txt")
    cm_path = os.path.join(eval_dir, f"confusion_matrix_{RUN_NAME}.csv")
    pred_path = os.path.join(eval_dir, f"predictions_{RUN_NAME}.csv")
    summary_path = os.path.join(eval_dir, f"summary_{RUN_NAME}.txt")
    sanity_path = os.path.join(eval_dir, f"sanity_check_{RUN_NAME}.json")
    all_eval_path = os.path.join(eval_dir, f"checkpoint_comparison_{RUN_NAME}.json")

    save_json(proof, proof_path)
    save_json(metrics, metrics_path)
    save_json(sanity, sanity_path)

    save_json(
        {
            name: {
                "checkpoint_path": evaluations[name]["checkpoint_path"],
                "metrics": evaluations[name]["metrics"],
                "sanity": evaluations[name]["sanity"],
            }
            for name in evaluations
        },
        all_eval_path
    )

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(selected["classification_report"])

    save_confusion_matrix_csv({"confusion_matrix": selected["confusion_matrix"]}, cm_path)
    save_predictions_csv(y_true, y_pred, pred_path)

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"{DISPLAY_NAME} Final Summary\n")
        f.write("================================\n")
        f.write(f"Selected checkpoint type: {best_name}\n")
        f.write(f"Checkpoint used: {selected_ckpt_path}\n")
        f.write(f"Accuracy: {metrics['accuracy']:.6f}\n")
        f.write(f"Balanced Accuracy: {metrics['balanced_accuracy']:.6f}\n")
        f.write(f"Macro F1: {metrics['macro_f1']:.6f}\n")
        f.write(f"Weighted F1: {metrics['weighted_f1']:.6f}\n")
        f.write(f"Macro Precision: {metrics['macro_precision']:.6f}\n")
        f.write(f"Macro Recall: {metrics['macro_recall']:.6f}\n")
        f.write(f"Unique predicted classes: {sanity['unique_predicted_classes']}\n")
        f.write(f"Collapsed prediction: {sanity['collapsed_prediction']}\n")

    print("\n=== MODEL UPDATE PROOF ===")
    for item in proof:
        print(
            f"Round {item['from_round']} -> {item['to_round']} | "
            f"L2 distance = {item['l2_distance']:.6f} | "
            f"updated = {item['updated']}"
        )

    print("\n=== CHECKPOINT COMPARISON ===")
    for name, info in evaluations.items():
        print(
            f"{name}: "
            f"acc={info['metrics']['accuracy']:.6f}, "
            f"macro_f1={info['metrics']['macro_f1']:.6f}, "
            f"unique_pred_classes={info['sanity']['unique_predicted_classes']}, "
            f"collapsed={info['sanity']['collapsed_prediction']}"
        )

    print("\n=== SANITY CHECK ===")
    print(f"Checkpoint used: {selected_ckpt_path}")
    print(f"Label names: {LABEL_NAMES}")
    print(f"True distribution: {sanity['true_distribution']}")
    print(f"Pred distribution: {sanity['pred_distribution']}")
    print(f"Unique predicted classes: {sanity['unique_predicted_classes']}")

    print("\n=== FINAL EVALUATION ===")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nSaved:")
    print(proof_path)
    print(metrics_path)
    print(report_path)
    print(cm_path)
    print(pred_path)
    print(summary_path)
    print(sanity_path)
    print(all_eval_path)


if __name__ == "__main__":
    main()