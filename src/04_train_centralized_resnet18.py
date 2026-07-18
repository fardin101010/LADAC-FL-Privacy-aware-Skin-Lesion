import os
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import HAM10000Dataset
from model import build_model
from preprocess import get_train_transforms, get_test_transforms
from utils import load_config, ensure_dir, get_device, set_seed


def create_class_weights(csv_file, num_classes=7):
    df = pd.read_csv(csv_file)
    labels = df["label"].values
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(num_classes),
        y=labels
    )
    return torch.tensor(class_weights, dtype=torch.float)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0

    for images, labels in tqdm(loader, desc="Train", leave=False):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        preds = torch.argmax(outputs, dim=1)
        total_loss += loss.item() * images.size(0)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)

    return total_loss / total_samples, total_correct / total_samples


def validate(model, loader, criterion, device):
    model.eval()
    total_loss, total_correct, total_samples = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Valid", leave=False):
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            preds = torch.argmax(outputs, dim=1)
            total_loss += loss.item() * images.size(0)
            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)

    return total_loss / total_samples, total_correct / total_samples


def main():
    set_seed(42)
    cfg = load_config()

    train_csv = cfg["paths"]["train_csv"]
    test_csv = cfg["paths"]["test_csv"]
    checkpoints_dir = cfg["paths"]["checkpoints"]

    model_name = cfg["training"]["model_name"]
    batch_size = cfg["training"]["batch_size"]
    lr = cfg["training"]["learning_rate"]
    num_epochs = cfg["training"]["num_epochs"]
    patience = cfg["training"]["patience"]
    image_size = cfg["data"]["image_size"]
    num_classes = cfg["data"]["num_classes"]

    ensure_dir(checkpoints_dir)
    device = get_device()
    print(f"Using device: {device}")

    train_dataset = HAM10000Dataset(
        train_csv,
        transform=get_train_transforms(image_size)
    )
    test_dataset = HAM10000Dataset(
        test_csv,
        transform=get_test_transforms(image_size)
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_model(model_name=model_name, num_classes=num_classes).to(device)

    class_weights = create_class_weights(train_csv, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    best_acc = 0.0
    best_val_loss = float("inf")
    best_model_state = None

    early_stop_counter = 0

    # Overfitting control settings
    min_delta = 0.001            # val loss improvement threshold
    max_gap = 0.12               # train_acc - val_acc gap threshold
    gap_patience = 2             # how many epochs tolerate large gap
    gap_counter = 0

    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, test_loader, criterion, device)
        scheduler.step(val_loss)

        generalization_gap = train_acc - val_acc

        print(f"\nEpoch [{epoch+1}/{num_epochs}]")
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.4f}")
        print(f"Gap (TrainAcc - ValAcc): {generalization_gap:.4f}")

        # Save best by accuracy
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                model.state_dict(),
                os.path.join(checkpoints_dir, "best_resnet18_centralized_acc.pth")
            )

        # Save best by loss + early stopping
        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            early_stop_counter = 0
        else:
            early_stop_counter += 1

        # Overfitting gap check
        if generalization_gap > max_gap and train_acc > 0.90:
            gap_counter += 1
            print(f"Warning: possible overfitting detected (gap={generalization_gap:.4f})")
        else:
            gap_counter = 0

        # Stop if no val-loss improvement
        if early_stop_counter >= patience:
            print("Early stopping triggered due to no validation loss improvement.")
            break

        # Stop if overfitting persists
        if gap_counter >= gap_patience:
            print("Training stopped due to persistent overfitting.")
            break

    if best_model_state is not None:
        torch.save(
            best_model_state,
            os.path.join(checkpoints_dir, "best_resnet18_centralized_loss.pth")
        )

    print(f"\nBest validation accuracy: {best_acc:.4f}")
    print(f"Best validation loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()