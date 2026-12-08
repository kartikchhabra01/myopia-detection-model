"""Manifest-backed dataset interfaces."""

from .classification import FolderLabelDataset
from .dataset import ManifestImageDataset

__all__ = ["FolderLabelDataset", "ManifestImageDataset"]
