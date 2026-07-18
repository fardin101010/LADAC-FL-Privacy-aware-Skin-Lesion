from pathlib import Path
import pandas as pd
from utils import load_config, ensure_dir


def build_image_path(image_id, part1_dir, part2_dir):
    p1 = Path(part1_dir) / f"{image_id}.jpg"
    p2 = Path(part2_dir) / f"{image_id}.jpg"

    if p1.exists():
        return str(p1).replace("\\", "/")
    if p2.exists():
        return str(p2).replace("\\", "/")
    return None


def main():
    cfg = load_config()
    metadata_csv = cfg["paths"]["metadata_csv"]
    clean_csv = cfg["paths"]["clean_metadata_csv"]
    part1_dir = cfg["paths"]["images_part1"]
    part2_dir = cfg["paths"]["images_part2"]

    ensure_dir(str(Path(clean_csv).parent))

    df = pd.read_csv(metadata_csv)

    required_cols = ["image_id", "lesion_id", "dx"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    df["image_path"] = df["image_id"].apply(
        lambda x: build_image_path(x, part1_dir, part2_dir)
    )

    missing_df = df[df["image_path"].isna()].copy()
    clean_df = df[df["image_path"].notna()].copy()

    clean_df.to_csv(clean_csv, index=False)

    print(f"Total rows: {len(df)}")
    print(f"Clean rows: {len(clean_df)}")
    print(f"Missing rows: {len(missing_df)}")
    print(f"Saved clean metadata: {clean_csv}")

    if len(missing_df) > 0:
        missing_path = str(Path(clean_csv).with_name("missing_images.csv"))
        missing_df.to_csv(missing_path, index=False)
        print(f"Saved missing image list: {missing_path}")

    print("\nClass distribution:")
    print(clean_df["dx"].value_counts())


if __name__ == "__main__":
    main()