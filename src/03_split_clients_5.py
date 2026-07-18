import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from utils import load_config, ensure_dir

LABEL_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def _get_group_col(df: pd.DataFrame) -> str:
    """
    Prefer lesion-level grouping so same lesion never goes to multiple clients.
    Fallback to image_id if lesion_id missing.
    """
    if "lesion_id" in df.columns:
        return "lesion_id"
    if "image_id" in df.columns:
        return "image_id"
    raise ValueError("Need either 'lesion_id' or 'image_id' column for safe split.")


def _ensure_label_col(df: pd.DataFrame) -> pd.DataFrame:
    """
    Make sure both dx and numeric label exist.
    """
    df = df.copy()

    if "dx" not in df.columns and "label" not in df.columns:
        raise ValueError("CSV must contain either 'dx' or 'label' column.")

    if "dx" not in df.columns and "label" in df.columns:
        id_to_name = {i: name for i, name in enumerate(LABEL_NAMES)}
        df["dx"] = df["label"].map(id_to_name)

    if "label" not in df.columns and "dx" in df.columns:
        name_to_id = {name: i for i, name in enumerate(LABEL_NAMES)}
        df["label"] = df["dx"].map(name_to_id)

    return df


def _build_group_table(train_df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """
    One row per lesion/image group. Each group gets one label.
    Assumes one lesion belongs to one class.
    """
    group_df = (
        train_df.groupby(group_col)
        .agg(
            label=("label", lambda x: x.iloc[0]),
            dx=("dx", lambda x: x.iloc[0]),
            num_samples=("label", "size")
        )
        .reset_index()
    )

    # sanity check: one group should not contain multiple classes
    bad_groups = (
        train_df.groupby(group_col)["label"]
        .nunique()
        .reset_index(name="n_unique")
    )
    bad_groups = bad_groups[bad_groups["n_unique"] > 1]
    if len(bad_groups) > 0:
        raise ValueError(
            f"Found {len(bad_groups)} groups with multiple labels. "
            f"Please fix metadata before splitting."
        )

    return group_df


def dirichlet_group_split_balanced(
    train_df: pd.DataFrame,
    num_clients: int = 5,
    alpha: float = 0.5,
    seed: int = 42,
    min_samples_per_client: int = 300,
    min_classes_per_client: int = 3,
    max_attempts: int = 500,
):
    """
    Non-IID split at lesion/image-group level using Dirichlet.
    This prevents same lesion from appearing in multiple clients.
    """
    rng = np.random.default_rng(seed)
    train_df = _ensure_label_col(train_df)

    group_col = _get_group_col(train_df)
    group_df = _build_group_table(train_df, group_col)

    classes = sorted(group_df["label"].unique())

    for attempt in range(max_attempts):
        client_groups = [[] for _ in range(num_clients)]

        for cls in classes:
            cls_groups = group_df[group_df["label"] == cls][group_col].to_numpy()
            rng.shuffle(cls_groups)

            proportions = rng.dirichlet([alpha] * num_clients)
            split_points = (np.cumsum(proportions) * len(cls_groups)).astype(int)[:-1]
            split_cls_groups = np.split(cls_groups, split_points)

            for client_id, grp_ids in enumerate(split_cls_groups):
                client_groups[client_id].extend(grp_ids.tolist())

        client_dfs = []
        valid = True

        for i in range(num_clients):
            cdf = train_df[train_df[group_col].isin(client_groups[i])].copy()
            cdf = cdf.sample(frac=1.0, random_state=seed).reset_index(drop=True)

            if len(cdf) < min_samples_per_client:
                valid = False
                break

            n_classes = cdf["label"].nunique()
            if n_classes < min_classes_per_client:
                valid = False
                break

            client_dfs.append(cdf)

        if valid:
            print(f"Accepted split for alpha={alpha} after {attempt + 1} attempt(s)")
            return client_dfs

    raise RuntimeError(
        f"Could not create valid lesion-level split for alpha={alpha}. "
        f"Try lowering min_samples_per_client or min_classes_per_client."
    )


def split_client_train_val(
    client_df: pd.DataFrame,
    val_size: float = 0.2,
    seed: int = 42,
):
    """
    Per-client train/val split.
    Prefer stratified split. Fallback to random split if a class is too small.
    """
    client_df = client_df.copy()

    try:
        train_part, val_part = train_test_split(
            client_df,
            test_size=val_size,
            random_state=seed,
            stratify=client_df["label"],
        )
    except Exception:
        train_part, val_part = train_test_split(
            client_df,
            test_size=val_size,
            random_state=seed,
            shuffle=True,
        )

    return (
        train_part.reset_index(drop=True),
        val_part.reset_index(drop=True),
    )


def save_clients_with_val(client_dfs, output_dir, seed=42):
    """
    Save:
      client_1_train.csv
      client_1_val.csv
      ...
      client_5_train.csv
      client_5_val.csv
    """
    ensure_dir(output_dir)

    for i, cdf in enumerate(client_dfs, start=1):
        train_df, val_df = split_client_train_val(cdf, val_size=0.2, seed=seed)

        train_path = os.path.join(output_dir, f"client_{i}_train.csv")
        val_path = os.path.join(output_dir, f"client_{i}_val.csv")

        train_df.to_csv(train_path, index=False)
        val_df.to_csv(val_path, index=False)

        print(
            f"Saved client {i}: "
            f"train={len(train_df)} | val={len(val_df)}"
        )


def plot_distribution(client_dfs, alpha, save_path):
    counts = []
    for cdf in client_dfs:
        class_counts = cdf["dx"].value_counts().reindex(LABEL_NAMES, fill_value=0)
        counts.append(class_counts.values)

    counts = np.array(counts)

    fig, ax = plt.subplots(figsize=(11, 6))
    bottom = np.zeros(len(client_dfs))

    for j, class_name in enumerate(LABEL_NAMES):
        ax.bar(
            [f"Client {i + 1}" for i in range(len(client_dfs))],
            counts[:, j],
            bottom=bottom,
            label=class_name
        )
        bottom += counts[:, j]

    ax.set_title(f"Lesion-level Non-IID split across {len(client_dfs)} clients (alpha={alpha})")
    ax.set_ylabel("Number of samples")
    ax.legend(title="Classes", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def print_client_stats(client_dfs):
    for i, cdf in enumerate(client_dfs, start=1):
        print(f"\nClient {i}")
        print(f"Samples: {len(cdf)}")
        if "lesion_id" in cdf.columns:
            print(f"Unique lesions: {cdf['lesion_id'].nunique()}")
        elif "image_id" in cdf.columns:
            print(f"Unique images: {cdf['image_id'].nunique()}")
        print("Class distribution:")
        print(cdf["dx"].value_counts())


def main():
    cfg = load_config()
    train_csv = cfg["paths"]["train_csv"]
    clients_root = cfg["paths"]["clients_root"]
    num_clients = cfg["federated"].get("num_clients", 5)

    train_df = pd.read_csv(train_csv)
    train_df = _ensure_label_col(train_df)

    if num_clients != 5:
        print(f"[INFO] num_clients from config = {num_clients}. "
              f"This script is designed for 5 clients, but will still run.")

    for alpha in [0.1, 0.5, 1.0]:
        client_dfs = dirichlet_group_split_balanced(
            train_df=train_df,
            num_clients=num_clients,
            alpha=alpha,
            seed=42,
            min_samples_per_client=300,
            min_classes_per_client=3,
            max_attempts=500,
        )

        alpha_dir = os.path.join(clients_root, f"alpha_{str(alpha).replace('.', '_')}")
        ensure_dir(alpha_dir)

        save_clients_with_val(client_dfs, alpha_dir, seed=42)

        plot_path = os.path.join(
            alpha_dir,
            f"client_distribution_alpha_{str(alpha).replace('.', '_')}.png"
        )
        plot_distribution(client_dfs, alpha, plot_path)

        print(f"\n========== Alpha = {alpha} ==========")
        print_client_stats(client_dfs)
        print(f"\nSaved plot: {plot_path}")


if __name__ == "__main__":
    main()