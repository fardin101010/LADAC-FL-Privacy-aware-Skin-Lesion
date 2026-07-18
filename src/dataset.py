import os
from PIL import Image
import pandas as pd
import torch
from torch.utils.data import Dataset


LABEL_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


class HAM10000Dataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.df = pd.read_csv(csv_file).reset_index(drop=True)
        self.transform = transform

        # standardize columns
        self.df = self._normalize_columns(self.df)

        required_columns = ["image_path", "label"]
        for col in required_columns:
            if col not in self.df.columns:
                raise ValueError(f"Missing required column: {col}")

        # remove missing paths
        self.df = self.df[self.df["image_path"].notna()].reset_index(drop=True)

        if len(self.df) == 0:
            raise ValueError(f"No valid samples found in {csv_file}")

    def _normalize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # dx -> label
        if "label" not in df.columns:
            if "dx" in df.columns:
                name_to_id = {name: i for i, name in enumerate(LABEL_NAMES)}
                df["label"] = df["dx"].map(name_to_id)
            else:
                raise ValueError("CSV must contain either 'label' or 'dx'.")

        # image path
        if "image_path" not in df.columns:
            # fallback if image_id exists and path not built yet
            if "image_id" in df.columns:
                raise ValueError(
                    "Found image_id but no image_path. "
                    "Please generate image_path in preprocessing first."
                )

        return df

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        image_path = row["image_path"]
        label = int(row["label"])

        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)

    def get_labels(self):
        return self.df["label"].tolist()