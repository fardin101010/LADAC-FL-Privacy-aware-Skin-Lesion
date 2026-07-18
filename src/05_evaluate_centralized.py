import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import HAM10000Dataset
from model import build_model
from preprocess import get_test_transforms
from metrics import compute_metrics
from utils import load_config, load_class_map, get_device, save_json


def main():
    cfg = load_config()
    class_map = load_class_map()
    label_names = [k for k, v in sorted(class_map.items(), key=lambda x: x[1])]

    test_csv = cfg["paths"]["test_csv"]
    ckpt_path = os.path.join(cfg["paths"]["checkpoints"], "best_resnet18_centralized_acc.pth")
    results_path = os.path.join(cfg["paths"]["results"], "centralized_resnet18_metrics.json")

    device = get_device()

    model = build_model("resnet18", num_classes=cfg["data"]["num_classes"]).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    test_dataset = HAM10000Dataset(test_csv, transform=get_test_transforms(cfg["data"]["image_size"]))
    test_loader = DataLoader(test_dataset, batch_size=cfg["training"]["batch_size"], shuffle=False, num_workers=0)

    y_true, y_pred = [], []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluate"):
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()

            y_pred.extend(preds.tolist())
            y_true.extend(labels.numpy().tolist())

    metrics = compute_metrics(y_true, y_pred, label_names=label_names)
    save_json(metrics, results_path)

    print("\nCentralized Evaluation:")
    for k, v in metrics.items():
        if k not in ["confusion_matrix", "classification_report"]:
            print(f"{k}: {v}")

    print("\nClassification Report:")
    print(metrics["classification_report"])
    print(f"\nSaved metrics: {results_path}")


if __name__ == "__main__":
    main()