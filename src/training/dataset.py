"""PyTorch Dataset wrapper for preprocessed Phase 3 face manifests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.features.frequency import extract_frequency_feature_vector

LABEL_MAP = {"real": 0, "fake": 1}


class DeepfakeSubsetDataset(Dataset):
    """Loads standardized face crops from manifest.csv for a given split."""

    def __init__(
        self,
        manifest_csv: Path,
        data_root: Path,
        split: str,
        transform=None,
        with_freq: bool = False,
        max_samples: int | None = None,
        seed: int = 42,
    ) -> None:
        df = pd.read_csv(manifest_csv)
        df = df[df["split"] == split].copy()
        if df.empty:
            raise ValueError(f"No rows found for split='{split}' in {manifest_csv}")

        if max_samples is not None and max_samples < len(df):
            # Stratified balanced subsample when running smoke tests
            half = max(1, max_samples // 2)
            parts = []
            for lbl in ("real", "fake"):
                sub = df[df["label"] == lbl]
                if not sub.empty:
                    parts.append(sub.sample(n=min(len(sub), half), random_state=seed))
            df = pd.concat(parts, ignore_index=True)

        self.df = df.reset_index(drop=True)
        self.data_root = Path(data_root)
        self.transform = transform
        self.with_freq = with_freq

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self.data_root / str(row["processed_path"])
        pil_img = Image.open(img_path).convert("RGB")
        label = torch.tensor(LABEL_MAP[str(row["label"])], dtype=torch.float32)

        freq_tensor = torch.empty(0, dtype=torch.float32)
        if self.with_freq:
            gray = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)
            freq_vec = extract_frequency_feature_vector(gray)
            freq_tensor = torch.from_numpy(freq_vec)

        img_tensor = self.transform(pil_img) if self.transform is not None else pil_img
        if self.with_freq:
            return img_tensor, freq_tensor, label
        return img_tensor, label

