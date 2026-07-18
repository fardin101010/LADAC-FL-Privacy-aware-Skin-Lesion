import copy
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from dataset import HAM10000Dataset
from preprocess import get_train_transforms, get_test_transforms


def make_class_weights(labels, num_classes):
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts[counts == 0] = 1.0
    weights = counts.sum() / counts
    weights = weights / weights.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float32)


def cosine_similarity_state_dict(local_state, global_state):
    local_vecs = []
    global_vecs = []

    for key in local_state.keys():
        if torch.is_floating_point(local_state[key]):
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

    # normalize from [-1, 1] to [0, 1]
    return float((cos_sim + 1.0) / 2.0)


class FLClient:
    def __init__(self, client_id, train_csv, val_csv, model_fn, cfg, device):
        self.client_id = client_id
        self.train_csv = train_csv
        self.val_csv = val_csv
        self.model_fn = model_fn
        self.cfg = cfg
        self.device = device

        self.batch_size = cfg["training"].get("batch_size", 32)
        self.lr = cfg["training"].get("learning_rate", 1e-3)
        self.num_classes = cfg["data"].get("num_classes", 7)
        self.image_size = cfg["data"].get("image_size", 224)

        self.local_epochs = cfg["federated"].get(
            "local_epochs",
            cfg["training"].get("local_epochs", 1)
        )
        self.num_workers = cfg["training"].get("num_workers", 0)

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

    def _train_one_epoch(self):
        self.model.train()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for images, labels in self.train_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            preds = torch.argmax(outputs, dim=1)
            total_loss += loss.item() * images.size(0)
            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)

        avg_loss = total_loss / max(total_samples, 1)
        avg_acc = total_correct / max(total_samples, 1)
        return avg_loss, avg_acc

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

    def train(self, global_state):
        self.set_weights(global_state)

        train_loss = None
        train_acc = None

        for _ in range(self.local_epochs):
            train_loss, train_acc = self._train_one_epoch()

        metrics = self.evaluate()
        local_state = copy.deepcopy(self.model.state_dict())
        similarity = cosine_similarity_state_dict(local_state, global_state)

        return {
            "weights": local_state,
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
        }