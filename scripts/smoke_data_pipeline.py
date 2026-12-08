"""Read a single batch from the existing audit manifest; never trains a model."""

import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from src.config import load_config
from src.data.dataloaders import create_data_loader
from src.data.dataset import ManifestImageDataset


def main() -> None:
    data_config = load_config(REPOSITORY_ROOT / "configs" / "data.json")
    pipeline_config = load_config(REPOSITORY_ROOT / "configs" / "pipeline.json")
    dataset_root = REPOSITORY_ROOT / str(data_config["dataset_root"])
    manifest_path = REPOSITORY_ROOT / str(data_config["reports_dir"]) / "image_manifest.csv"
    dataset = ManifestImageDataset(
        dataset_root,
        manifest_path,
        transform_config=pipeline_config["transforms"],
        verify_sha256_on_first_load=bool(pipeline_config["verify_sha256_on_first_load"]),
        include_provisional_folder_label=bool(pipeline_config["include_provisional_folder_label"]),
    )
    loader = create_data_loader(
        dataset,
        batch_size=int(pipeline_config["batch_size"]),
        num_workers=int(pipeline_config["num_workers"]),
    )
    batch = next(iter(loader))
    print(f"Manifest rows: {len(dataset):,}")
    print(f"Exact duplicate groups: {len(dataset.exact_hash_groups):,}")
    print(f"Loaded image batch shape: {tuple(batch['image'].shape)}")
    print(f"First relative path: {batch['relative_image_path'][0]}")
    print(f"Label status: {batch['label_status'][0]}")
    print("No partition was created and no model was trained.")


if __name__ == "__main__":
    main()
