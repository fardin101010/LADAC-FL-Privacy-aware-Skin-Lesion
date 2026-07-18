import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LinearSegmentedColormap

# ============================================================
# LOCAL FILE CONFIGURATION (updated for current environment)
# ============================================================
BASE_RESULTS = r"E:\Thesis\skin_fl_q1_v2\outputs\results"

FROZEN_FOLDER = (
    "layerwise_scaffold_tuned_secure_alpha05_"
    "lr1e-4_ep1_dpclip0p05_noise0p0001_enc"
)

UNFROZEN_FOLDER = (
    "layerwise_scaffold_warmstart_nobnfreeze_secure_alpha05_"
    "lr1e-4_ep1_dpclip0p05_noise0p0001_enc"
)

FROZEN_CSV = os.path.join(
    BASE_RESULTS,
    FROZEN_FOLDER,
    "confusion_matrix_layerwise_scaffold_tuned_secure_alpha05_"
    "lr1e-4_ep1_dpclip0p05_noise0p0001_enc.csv"
)
UNFROZEN_CSV = os.path.join(
    BASE_RESULTS,
    UNFROZEN_FOLDER,
    "confusion_matrix_layerwise_scaffold_warmstart_nobnfreeze_secure_alpha05_"
    "lr1e-4_ep1_dpclip0p05_noise0p0001_enc.csv"
)

SAVE_DIR = os.path.join(
    BASE_RESULTS,
    "layerwise_confusion_matrix_figures"
)
os.makedirs(SAVE_DIR, exist_ok=True)

OUTPUT_PNG = os.path.join(SAVE_DIR, "normalized_confusion_matrices_layerwise_alpha05_journal.png")
OUTPUT_PDF = os.path.join(SAVE_DIR, "normalized_confusion_matrices_layerwise_alpha05_journal.pdf")

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

# ============================================================
# LOAD CONFUSION MATRIX ROBUSTLY
# ============================================================
def load_confusion_matrix(csv_path):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Confusion matrix file not found:\n{csv_path}")

    df = pd.read_csv(csv_path)

    unnamed_columns = [col for col in df.columns if str(col).lower().startswith("unnamed")]
    if unnamed_columns:
        df = df.drop(columns=unnamed_columns)

    numeric_df = df.apply(pd.to_numeric, errors="coerce")
    numeric_df = numeric_df.dropna(axis=0, how="all").dropna(axis=1, how="all")
    matrix = numeric_df.to_numpy(dtype=float)

    if matrix.shape != (7, 7):
        raw_df = pd.read_csv(csv_path, header=None)
        raw_numeric = raw_df.apply(pd.to_numeric, errors="coerce")
        raw_numeric = raw_numeric.dropna(axis=0, how="all").dropna(axis=1, how="all")
        matrix = raw_numeric.to_numpy(dtype=float)

    if matrix.shape != (7, 7):
        raise ValueError(
            f"Expected a 7x7 confusion matrix, but received shape {matrix.shape}\nFile: {csv_path}"
        )

    return matrix


# ============================================================
# ROW NORMALIZATION
# ============================================================
def normalize_confusion_matrix(cm):
    row_sums = cm.sum(axis=1, keepdims=True)
    normalized = np.divide(
        cm,
        row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums != 0,
    )
    return normalized * 100.0


# ============================================================
# JOURNAL-FRIENDLY COLOR MAP
# ============================================================
def build_journal_cmap():
    # Clean white-to-blue sequential palette for readability in print and PDF.
    colors = [
        "#ffffff",  # 0%
        "#eef4fb",
        "#d6e4f5",
        "#adcbe8",
        "#7eaed9",
        "#4f8bc8",
        "#2563b8",
    ]
    return LinearSegmentedColormap.from_list("journal_blues", colors)


# ============================================================
# DRAW ONE NORMALIZED MATRIX
# ============================================================
def draw_normalized_matrix(ax, normalized_cm, class_names, title, cmap, color_norm):
    image = ax.imshow(
        normalized_cm,
        cmap=cmap,
        norm=color_norm,
        interpolation="nearest",
        aspect="equal",
    )

    ax.set_title(title, fontsize=14, pad=12, fontweight="semibold")
    ax.set_xlabel("Predicted class", fontsize=12)
    ax.set_ylabel("True class", fontsize=12)

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=11)
    ax.set_yticklabels(class_names, fontsize=11)

    # Light grid to separate cells cleanly.
    ax.set_xticks(np.arange(-0.5, len(class_names), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(class_names), 1), minor=True)
    ax.grid(which="minor", color="#cbd5e1", linestyle="-", linewidth=0.7)
    ax.tick_params(which="minor", bottom=False, left=False)

    for row in range(normalized_cm.shape[0]):
        for col in range(normalized_cm.shape[1]):
            value = normalized_cm[row, col]
            label = "0" if abs(value) < 0.05 else f"{value:.1f}"

            # Dark text on light cells, white text on dark cells.
            text_color = "white" if value >= 65 else "#111827"
            fontweight = "semibold" if row == col else "normal"

            ax.text(
                col,
                row,
                label,
                ha="center",
                va="center",
                fontsize=11,
                color=text_color,
                fontweight=fontweight,
            )

    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
        spine.set_color("#475569")

    return image


# ============================================================
# MAIN
# ============================================================
def main():
    frozen_cm = load_confusion_matrix(FROZEN_CSV)
    unfrozen_cm = load_confusion_matrix(UNFROZEN_CSV)

    frozen_normalized = normalize_confusion_matrix(frozen_cm)
    unfrozen_normalized = normalize_confusion_matrix(unfrozen_cm)

    color_norm = Normalize(vmin=0, vmax=100)
    cmap = build_journal_cmap()

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
    })

    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(15.5, 6.2), constrained_layout=False)

    draw_normalized_matrix(
        axes[0],
        frozen_normalized,
        CLASS_NAMES,
        r"Frozen BN LA-SCAFFOLD, $\alpha = 0.5$",
        cmap,
        color_norm,
    )

    right_image = draw_normalized_matrix(
        axes[1],
        unfrozen_normalized,
        CLASS_NAMES,
        r"Unfrozen BN LA-SCAFFOLD, $\alpha = 0.5$",
        cmap,
        color_norm,
    )

    fig.suptitle(
        r"Normalized Confusion Matrices of Secure Layer-wise Adaptive SCAFFOLD at $\alpha = 0.5$",
        fontsize=18,
        y=0.98,
        fontweight="semibold",
    )

    fig.subplots_adjust(left=0.07, right=0.90, bottom=0.16, top=0.83, wspace=0.33)

    colorbar_axis = fig.add_axes([0.92, 0.23, 0.018, 0.49])
    colorbar = fig.colorbar(right_image, cax=colorbar_axis, ticks=[0, 20, 40, 60, 80, 100])
    colorbar.set_label("Percentage of true class (%)", fontsize=12)
    colorbar.ax.tick_params(labelsize=11)
    colorbar.outline.set_linewidth(0.8)

    fig.savefig(OUTPUT_PNG, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUTPUT_PDF, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print("Figure generated successfully.")
    print(f"PNG saved to:\n{OUTPUT_PNG}")
    print(f"PDF saved to:\n{OUTPUT_PDF}")


if __name__ == "__main__":
    main()