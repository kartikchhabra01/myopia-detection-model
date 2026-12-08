"""Explicit opt-in adapter for exploratory use of unverified folder labels."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch.utils.data import Dataset

from .dataset import ManifestImageDataset


class FolderLabelDataset(Dataset):
    """Expose folder-derived classes as numeric targets only with explicit consent.

    The returned target is a dataset folder convention and is not clinically
    verified ground truth. The required opt-in prevents accidental use.
    """

    def __init__(
        self,
        dataset: ManifestImageDataset,
        class_mapping: Mapping[str, int],
        *,
        allow_unverified_folder_labels: bool = False,
    ) -> None:
        if not allow_unverified_folder_labels:
            raise ValueError(
                "Folder labels are unverified; set allow_unverified_folder_labels=True "
                "for an explicitly exploratory classification run"
            )
        if not class_mapping or set(class_mapping.values()) != {0, 1}:
            raise ValueError("class_mapping must map the two folders to binary values 0 and 1")
        self.dataset = dataset
        self.class_mapping = dict(class_mapping)
        unknown = sorted({r.provisional_label for r in dataset.records} - set(self.class_mapping))
        if unknown:
            raise ValueError(f"No configured class mapping for folder labels: {', '.join(unknown)}")

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, object]:
        sample = dict(self.dataset[index])
        folder = self.dataset.records[index].provisional_label
        sample["target"] = torch.tensor(self.class_mapping[folder], dtype=torch.float32)
        sample["target_status"] = "unverified_dataset_folder_label"
        return sample
