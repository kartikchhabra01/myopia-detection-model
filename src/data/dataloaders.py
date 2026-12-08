"""Batched loading helpers; partition creation remains intentionally absent."""

from torch.utils.data import DataLoader

from .dataset import ManifestImageDataset


def create_data_loader(
    dataset: ManifestImageDataset,
    *,
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 0,
    drop_last: bool = False,
) -> DataLoader:
    """Create a batched loader for an explicitly selected dataset view."""
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=False,
    )
