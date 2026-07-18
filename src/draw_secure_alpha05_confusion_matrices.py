r"""
Draw thesis-ready confusion matrices for secure alpha=0.5 models.

Models:
1. FedAvg Secure alpha=0.5
2. FedProx Secure alpha=0.5
3. Quality Weighted Secure alpha=0.5
4. Quality + Similarity Secure alpha=0.5
5. Tuned Secure SCAFFOLD alpha=0.5

Place this file inside:
    E:\Thesis\skin_fl_q1_v2\src\46_draw_secure_alpha05_confusion_matrices.py

Run:
    cd /d E:\Thesis\skin_fl_q1_v2
    python src\46_draw_secure_alpha05_confusion_matrices.py

What it does:
- Reads the already-saved confusion-matrix CSV files for FedAvg, FedProx, QW, and QS.
- Evaluates the BEST tuned secure SCAFFOLD alpha=0.5 checkpoint on the same
  client-validation evaluation protocol used by the tuned SCAFFOLD training script.
- Saves five individual normalized confusion matrices.
- Saves one combined comparison figure in PNG and PDF.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader


# ============================================================
# Project paths and experiment names
# ============================================================

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

LABEL_ORDER = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

SCAFFOLD_EXPERIMENT = (
    "scaffold_tuned_secure_alpha05"
    "_lr1e-4_ep1"
    "_dpclip0p05"
    "_noise0p0001"
    "_enc"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "results"
    / "confusion_matrix_figures_secure_alpha05"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Existing CSV files produced by your evaluation scripts
MATRIX_SPECS: List[Tuple[str, str, Path]] = [
    (
        "fedavg_secure_alpha05",
        "FedAvg Secure, α = 0.5",
        PROJECT_ROOT
        / "outputs"
        / "results"
        / "fedavg_secure_alpha05"
        / "evaluation"
        / "confusion_matrix_fedavg_secure_alpha05.csv",
    ),
    (
        "fedprox_secure_alpha05",
        "FedProx Secure, α = 0.5",
        PROJECT_ROOT
        / "outputs"
        / "results"
        / "fedprox_secure_alpha05"
        / "evaluation"
        / "confusion_matrix_fedprox_secure_alpha05.csv",
    ),
    (
        "qw_secure_alpha05",
        "QW Secure, α = 0.5",
        PROJECT_ROOT
        / "outputs"
        / "results"
        / "qw_secure_alpha05"
        / "evaluation"
        / "confusion_matrix_qw_secure_alpha05.csv",
    ),
    (
        "qs_secure_alpha05",
        "QS Secure, α = 0.5",
        PROJECT_ROOT
        / "outputs"
        / "results"
        / "qs_secure_alpha05"
        / "evaluation"
        / "confusion_matrix_qs_secure_alpha05.csv",
    ),
]

SCAFFOLD_RESULT_DIR = (
    PROJECT_ROOT / "outputs" / "results" / SCAFFOLD_EXPERIMENT
)

SCAFFOLD_CHECKPOINT_DIR = (
    PROJECT_ROOT / "outputs" / "checkpoints" / SCAFFOLD_EXPERIMENT
)

SCAFFOLD_BEST_CHECKPOINT = (
    SCAFFOLD_CHECKPOINT_DIR / f"best_{SCAFFOLD_EXPERIMENT}.pth"
)

SCAFFOLD_BEST_CM_CSV = (
    SCAFFOLD_RESULT_DIR / f"confusion_matrix_best_{SCAFFOLD_EXPERIMENT}.csv"
)


# ============================================================
# General helpers
# ============================================================

def load_cm_csv(csv_path: Path) -> np.ndarray:
    """Load a 7x7 confusion matrix CSV and force the project label order."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Confusion-matrix CSV not found:\n{csv_path}")

    df = pd.read_csv(csv_path, index_col=0)

    missing_rows = [label for label in LABEL_ORDER if label not in df.index]
    missing_cols = [label for label in LABEL_ORDER if label not in df.columns]

    if missing_rows or missing_cols:
        raise ValueError(
            f"Unexpected labels in {csv_path}\n"
            f"Missing rows: {missing_rows}\n"
            f"Missing columns: {missing_cols}\n"
            f"Rows found: {list(df.index)}\n"
            f"Columns found: {list(df.columns)}"
        )

    df = df.loc[LABEL_ORDER, LABEL_ORDER]
    cm = df.to_numpy(dtype=np.int64)

    if cm.shape != (7, 7):
        raise ValueError(f"Expected a 7x7 matrix, got {cm.shape}: {csv_path}")

    return cm


def normalize_rows(cm: np.ndarray) -> np.ndarray:
    """Convert each true-class row to percentages."""
    cm = cm.astype(np.float64)
    row_sums = cm.sum(axis=1, keepdims=True)

    return np.divide(
        cm,
        row_sums,
        out=np.zeros_like(cm, dtype=np.float64),
        where=row_sums != 0,
    ) * 100.0


def choose_text_color(value: float, vmax: float) -> str:
    """Keep annotation text readable on light and dark cells."""
    return "white" if value > vmax * 0.50 else "black"


def draw_matrix_on_axis(
    ax: plt.Axes,
    cm_percent: np.ndarray,
    title: str,
    show_xlabel: bool = True,
    show_ylabel: bool = True,
    annotation_fontsize: int = 8,
):
    image = ax.imshow(cm_percent, vmin=0, vmax=100, aspect="equal")

    ax.set_title(title, fontsize=11, pad=10)
    ax.set_xticks(np.arange(len(LABEL_ORDER)))
    ax.set_yticks(np.arange(len(LABEL_ORDER)))
    ax.set_xticklabels(LABEL_ORDER, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(LABEL_ORDER, fontsize=9)

    ax.set_xlabel("Predicted class" if show_xlabel else "", fontsize=10)
    ax.set_ylabel("True class" if show_ylabel else "", fontsize=10)

    for i in range(cm_percent.shape[0]):
        for j in range(cm_percent.shape[1]):
            value = cm_percent[i, j]
            text = "0" if value == 0 else f"{value:.1f}"

            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=annotation_fontsize,
                color=choose_text_color(value, 100.0),
            )

    ax.set_xticks(np.arange(-0.5, len(LABEL_ORDER), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(LABEL_ORDER), 1), minor=True)
    ax.grid(which="minor", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    return image


def save_individual_figure(
    run_name: str,
    title: str,
    cm: np.ndarray,
):
    cm_percent = normalize_rows(cm)

    fig, ax = plt.subplots(figsize=(8.2, 7.0))

    image = draw_matrix_on_axis(
        ax=ax,
        cm_percent=cm_percent,
        title=title,
        show_xlabel=True,
        show_ylabel=True,
        annotation_fontsize=9,
    )

    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Percentage of true class (%)")

    fig.tight_layout()

    png_path = OUTPUT_DIR / f"{run_name}_confusion_matrix_normalized.png"
    pdf_path = OUTPUT_DIR / f"{run_name}_confusion_matrix_normalized.pdf"

    fig.savefig(png_path, dpi=400, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print(f"[SAVED] {png_path}")
    print(f"[SAVED] {pdf_path}")


# ============================================================
# Tuned secure SCAFFOLD best-checkpoint evaluation
# ============================================================

def import_tuned_scaffold_base():
    base_script = SRC_DIR / "40_train_scaffold_tuned_alpha05.py"

    if not base_script.exists():
        raise FileNotFoundError(
            "The tuned SCAFFOLD base script is required but was not found:\n"
            f"{base_script}"
        )

    spec = importlib.util.spec_from_file_location(
        "scaffold_tuned_base_for_cm",
        base_script,
    )

    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import: {base_script}")

    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)

    return base


def is_plain_state_dict(obj) -> bool:
    return (
        isinstance(obj, dict)
        and len(obj) > 0
        and all(torch.is_tensor(value) for value in obj.values())
    )


def extract_model_state(checkpoint):
    """
    Supports both a plain PyTorch state_dict and common full-checkpoint formats.
    """
    if is_plain_state_dict(checkpoint):
        return checkpoint

    if not isinstance(checkpoint, dict):
        raise TypeError(
            f"Unsupported checkpoint type: {type(checkpoint).__name__}"
        )

    candidate_keys = [
        "model_state_dict",
        "model_state",
        "global_model_state_dict",
        "global_model_state",
        "state_dict",
        "model",
    ]

    for key in candidate_keys:
        value = checkpoint.get(key)

        if is_plain_state_dict(value):
            print(f"[INFO] Loaded model weights from checkpoint key: {key}")
            return value

    available_keys = list(checkpoint.keys())

    raise KeyError(
        "Could not locate model weights in tuned SCAFFOLD checkpoint.\n"
        f"Available checkpoint keys: {available_keys}\n"
        "Add the correct key to candidate_keys in extract_model_state()."
    )


def build_tuned_scaffold_validation_loaders(base) -> List[DataLoader]:
    """
    Rebuilds the alpha_0_5 client-validation loaders used by
    43_train_scaffold_tuned_secure_alpha05.py.
    """
    clients_dir = PROJECT_ROOT / "data" / "clients_5" / "alpha_0_5"
    metadata_path = (
        PROJECT_ROOT
        / "data"
        / "metadata"
        / "HAM10000_metadata_clean.csv"
    )

    if not clients_dir.exists():
        raise FileNotFoundError(f"Client directory not found:\n{clients_dir}")

    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found:\n{metadata_path}")

    metadata_df = pd.read_csv(metadata_path)
    image_index = base.build_image_index(PROJECT_ROOT)

    _, val_transform = base.get_transforms()

    val_loaders: List[DataLoader] = []

    num_clients = int(getattr(base, "NUM_CLIENTS", 5))

    for client_id in range(1, num_clients + 1):
        val_csv = clients_dir / f"client_{client_id}_val.csv"

        if not val_csv.exists():
            raise FileNotFoundError(f"Client validation CSV not found:\n{val_csv}")

        val_dataset = base.HAMClientDataset(
            csv_path=val_csv,
            metadata_df=metadata_df,
            image_index=image_index,
            transform=val_transform,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=32,
            shuffle=False,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )

        val_loaders.append(val_loader)

        print(
            f"[INFO] Tuned SCAFFOLD client {client_id} "
            f"validation samples: {len(val_dataset)}"
        )

    return val_loaders


def generate_best_tuned_scaffold_cm(force_recompute: bool = False) -> Path:
    """
    Evaluate the BEST tuned secure SCAFFOLD alpha=0.5 checkpoint and
    save a confusion-matrix CSV.

    This is necessary because the original training script saves its
    ordinary confusion_matrix_*.csv from the final model after round 10,
    not necessarily from the best checkpoint.
    """
    if SCAFFOLD_BEST_CM_CSV.exists() and not force_recompute:
        print(
            "[INFO] Existing best tuned SCAFFOLD confusion matrix found:\n"
            f"       {SCAFFOLD_BEST_CM_CSV}"
        )
        return SCAFFOLD_BEST_CM_CSV

    if not SCAFFOLD_BEST_CHECKPOINT.exists():
        raise FileNotFoundError(
            "Best tuned secure SCAFFOLD checkpoint not found:\n"
            f"{SCAFFOLD_BEST_CHECKPOINT}"
        )

    base = import_tuned_scaffold_base()

    device = getattr(
        base,
        "DEVICE",
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )

    num_classes = int(getattr(base, "NUM_CLASSES", len(LABEL_ORDER)))

    model = base.create_model(num_classes).to(device)

    checkpoint = torch.load(
        SCAFFOLD_BEST_CHECKPOINT,
        map_location=device,
    )

    model_state = extract_model_state(checkpoint)
    model.load_state_dict(model_state, strict=True)
    model.eval()

    val_loaders = build_tuned_scaffold_validation_loaders(base)

    # The loss does not affect the predictions used for the confusion matrix.
    criterion = nn.CrossEntropyLoss()

    evaluation = base.evaluate_model(
        model=model,
        val_loaders=val_loaders,
        criterion=criterion,
    )

    y_true = np.asarray(evaluation["labels"], dtype=np.int64)
    y_pred = np.asarray(evaluation["preds"], dtype=np.int64)

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(LABEL_ORDER))),
    )

    SCAFFOLD_RESULT_DIR.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        cm,
        index=LABEL_ORDER,
        columns=LABEL_ORDER,
    ).to_csv(SCAFFOLD_BEST_CM_CSV)

    print(f"[INFO] Tuned SCAFFOLD best-checkpoint samples: {len(y_true)}")
    print(f"[INFO] Tuned SCAFFOLD best-checkpoint accuracy: {(y_true == y_pred).mean():.6f}")
    print(f"[SAVED] {SCAFFOLD_BEST_CM_CSV}")

    return SCAFFOLD_BEST_CM_CSV


# ============================================================
# Combined figure
# ============================================================

def save_combined_figure(
    matrices: List[Tuple[str, str, np.ndarray]],
):
    fig, axes = plt.subplots(
        nrows=2,
        ncols=3,
        figsize=(18, 11.5),
    )

    axes = axes.flatten()
    last_image = None

    for idx, (_, title, cm) in enumerate(matrices):
        last_image = draw_matrix_on_axis(
            ax=axes[idx],
            cm_percent=normalize_rows(cm),
            title=title,
            show_xlabel=True,
            show_ylabel=True,
            annotation_fontsize=7,
        )

    # Hide unused sixth panel
    for idx in range(len(matrices), len(axes)):
        axes[idx].axis("off")

    fig.suptitle(
        "Normalized Confusion Matrices of Secure Federated Models at α = 0.5",
        fontsize=16,
        y=0.995,
    )

    if last_image is not None:
        colorbar = fig.colorbar(
            last_image,
            ax=axes.tolist(),
            fraction=0.018,
            pad=0.02,
        )
        colorbar.set_label("Percentage of true class (%)")

    fig.subplots_adjust(
        left=0.06,
        right=0.91,
        top=0.93,
        bottom=0.08,
        wspace=0.25,
        hspace=0.35,
    )

    png_path = OUTPUT_DIR / "secure_alpha05_confusion_matrices_combined.png"
    pdf_path = OUTPUT_DIR / "secure_alpha05_confusion_matrices_combined.pdf"

    fig.savefig(png_path, dpi=400, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print(f"[SAVED] {png_path}")
    print(f"[SAVED] {pdf_path}")


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 90)
    print("SECURE ALPHA=0.5 CONFUSION-MATRIX FIGURE GENERATOR")
    print("=" * 90)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Output folder: {OUTPUT_DIR}")

    missing_csvs = [
        path
        for _, _, path in MATRIX_SPECS
        if not path.exists()
    ]

    if missing_csvs:
        missing_text = "\n".join(str(path) for path in missing_csvs)

        raise FileNotFoundError(
            "Some baseline confusion-matrix CSV files are missing.\n"
            "Run the corresponding prove/evaluate scripts first.\n\n"
            f"Missing files:\n{missing_text}"
        )

    scaffold_cm_path = generate_best_tuned_scaffold_cm(
        force_recompute=False
    )

    all_specs = MATRIX_SPECS + [
        (
            "scaffold_tuned_secure_alpha05_best",
            "Tuned Secure SCAFFOLD, α = 0.5\n(best checkpoint)",
            scaffold_cm_path,
        )
    ]

    matrices: List[Tuple[str, str, np.ndarray]] = []

    for run_name, title, csv_path in all_specs:
        cm = load_cm_csv(csv_path)
        matrices.append((run_name, title, cm))

        save_individual_figure(
            run_name=run_name,
            title=title,
            cm=cm,
        )

    save_combined_figure(matrices)

    print("\n" + "=" * 90)
    print("DONE")
    print("=" * 90)
    print("Generated figures:")
    print(f"  {OUTPUT_DIR}")
    print("\nUse the PDF version for the thesis when possible.")
    print("The PNG versions are saved at 400 DPI.")


if __name__ == "__main__":
    main()
