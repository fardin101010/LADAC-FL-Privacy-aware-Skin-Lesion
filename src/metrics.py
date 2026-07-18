import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report
)


def compute_metrics(y_true, y_pred, label_names=None):
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }

    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()

    if label_names is not None:
        metrics["classification_report"] = classification_report(
            y_true, y_pred, target_names=label_names, zero_division=0
        )
    return metrics


def softmax_confidence(logits):
    x = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(x)
    p = e / np.sum(e, axis=1, keepdims=True)
    return np.mean(np.max(p, axis=1))