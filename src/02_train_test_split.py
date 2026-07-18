import pandas as pd
from sklearn.model_selection import train_test_split
from utils import load_config, load_class_map, ensure_dir


def lesion_level_split(df, test_size=0.25, random_state=42):
    lesion_df = df.groupby("lesion_id").first().reset_index()

    train_lesions, test_lesions = train_test_split(
        lesion_df["lesion_id"],
        test_size=test_size,
        stratify=lesion_df["dx"],
        random_state=random_state
    )

    train_df = df[df["lesion_id"].isin(train_lesions)].copy()
    test_df = df[df["lesion_id"].isin(test_lesions)].copy()

    return train_df, test_df


def main():
    cfg = load_config()
    class_map = load_class_map()

    clean_csv = cfg["paths"]["clean_metadata_csv"]
    train_csv = cfg["paths"]["train_csv"]
    test_csv = cfg["paths"]["test_csv"]
    test_size = cfg["data"]["test_size"]

    ensure_dir("data/splits")

    df = pd.read_csv(clean_csv)
    df["label"] = df["dx"].map(class_map)

    if df["label"].isna().any():
        raise ValueError("Some labels were not mapped correctly.")

    df["label"] = df["label"].astype(int)

    train_df, test_df = lesion_level_split(df, test_size=test_size, random_state=42)

    train_df.to_csv(train_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    print(f"Train size: {len(train_df)}")
    print(f"Test size: {len(test_df)}")

    print("\nTrain class distribution:")
    print(train_df["dx"].value_counts())

    print("\nTest class distribution:")
    print(test_df["dx"].value_counts())

    print(f"\nSaved: {train_csv}")
    print(f"Saved: {test_csv}")


if __name__ == "__main__":
    main()