"""Run an explicitly opted-in pilot or full EfficientNetB0 experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.optim import Adam
from torch.utils.data import Subset

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from src.config import load_config
from src.data.classification import FolderLabelDataset
from src.data.dataloaders import create_data_loader
from src.data.dataset import ManifestImageDataset, assert_no_duplicate_hash_leakage
from src.data.splitting import create_three_way_splits
from src.data.transforms import build_image_transform
from src.models.efficientnet_b0 import build_efficientnet_b0
from src.training.engine import (
    assert_three_manifest_hashes_disjoint,
    assert_manifest_hashes_disjoint,
    evaluate,
    predict_with_details,
    _cuda_memory_record,
    run_two_stage_training,
    seed_everything,
    train_one_epoch,
)


def _load_configs() -> tuple[dict, dict, dict, dict]:
    return tuple(load_config(REPOSITORY_ROOT / "configs" / f"{name}.json")
                 for name in ("data", "pipeline", "model", "training"))  # type: ignore[return-value]


def _manifest_path(value: str, data_config: dict) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (REPOSITORY_ROOT / path).resolve()


def _build_dataset(root: Path, manifest: Path, transform_config: dict,
                   pipeline_config: dict, mapping: dict, allow_labels: bool) -> FolderLabelDataset:
    base = ManifestImageDataset(
        root,
        manifest,
        transform=build_image_transform(transform_config),
        verify_sha256_on_first_load=bool(pipeline_config["verify_sha256_on_first_load"]),
        include_provisional_folder_label=True,
    )
    return FolderLabelDataset(base, mapping, allow_unverified_folder_labels=allow_labels)


def make_pilot_indices(dataset: FolderLabelDataset, batch_size: int, seed: int) -> tuple[list[int], list[int]]:
    """Choose a tiny, deterministic, class-balanced, hash-disjoint pilot sample.

    These ephemeral indices are only for a smoke pilot. They are never saved as
    or represented as final train/validation/test partitions.
    """
    if batch_size < 2 or batch_size % 2:
        raise ValueError("Pilot batch_size must be an even integer of at least 2 to include both classes")
    base = dataset.dataset
    group_candidates: dict[int, list[tuple[str, int]]] = {0: [], 1: []}
    hash_label: dict[str, int] = {}
    seen: set[str] = set()
    for index, record in enumerate(base.records):
        label = dataset.class_mapping[record.provisional_label]
        previous = hash_label.setdefault(record.sha256, label)
        if previous != label:
            raise ValueError(f"Exact hash has conflicting folder-derived labels: {record.sha256}")
        if record.sha256 not in seen:
            group_candidates[label].append((record.sha256, index))
            seen.add(record.sha256)

    rng = random.Random(seed)
    per_class_per_batch = batch_size // 2
    train_indices: list[int] = []
    validation_indices: list[int] = []
    for label in (0, 1):
        candidates = group_candidates[label]
        rng.shuffle(candidates)
        needed = 2 * per_class_per_batch
        if len(candidates) < needed:
            raise ValueError(
                f"Pilot needs {needed} unique exact-hash groups for class {label}; found {len(candidates)}"
            )
        train_indices.extend(index for _, index in candidates[:per_class_per_batch])
        validation_indices.extend(index for _, index in candidates[per_class_per_batch:needed])

    assert_no_duplicate_hash_leakage(base, {
        "pilot_train_only": train_indices,
        "pilot_validation_only": validation_indices,
    })
    return train_indices, validation_indices


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def run_pilot(args: argparse.Namespace, configs: tuple[dict, dict, dict, dict]) -> Path:
    data_cfg, pipeline_cfg, model_cfg, training_cfg = configs
    if not args.allow_unverified_folder_labels:
        raise ValueError("Pass --allow-unverified-folder-labels to opt in to exploratory folder targets")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; pilot is configured to require CUDA and will not fall back")
    batch_size = args.batch_size or int(training_cfg["pilot_batch_size"])
    seed = int(training_cfg["seed"])
    seed_everything(seed, deterministic=bool(training_cfg.get("deterministic", True)))
    root = (REPOSITORY_ROOT / data_cfg["dataset_root"]).resolve()
    manifest = REPOSITORY_ROOT / data_cfg["reports_dir"] / "image_manifest.csv"
    mapping = training_cfg["class_mapping"]
    train_dataset = _build_dataset(root, manifest, training_cfg["train_transforms"], pipeline_cfg,
                                   mapping, True)
    validation_dataset = _build_dataset(root, manifest, training_cfg["validation_transforms"], pipeline_cfg,
                                        mapping, True)
    train_indices, val_indices = make_pilot_indices(train_dataset, batch_size, seed)
    train_view = Subset(train_dataset, train_indices)
    validation_view = Subset(validation_dataset, val_indices)
    train_loader = create_data_loader(train_view, batch_size=batch_size, shuffle=False, num_workers=0)
    validation_loader = create_data_loader(validation_view, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_efficientnet_b0(model_cfg, allow_weight_download=args.allow_weight_download)
    model.configure_initial_stage()
    device = torch.device("cuda")
    model.to(device)
    optimizer_cfg = training_cfg["optimizer"]
    optimizer = Adam(
        (p for p in model.parameters() if p.requires_grad),
        lr=float(training_cfg["initial_stage"]["learning_rate"]),
        betas=tuple(float(value) for value in optimizer_cfg["betas"]),
        eps=float(optimizer_cfg["epsilon"]),
        weight_decay=float(optimizer_cfg["weight_decay"]),
    )
    train_metrics = train_one_epoch(
        model, train_loader, optimizer, device,
        positive_class_index=int(training_cfg["positive_class_index"]),
        threshold=float(training_cfg["probability_threshold"]),
    )
    validation_metrics = evaluate(model, validation_loader, device,
                                  positive_class_index=int(training_cfg["positive_class_index"]),
                                  threshold=float(training_cfg["probability_threshold"]))

    now = datetime.now(timezone.utc).strftime("pilot-%Y%m%dT%H%M%S.%fZ")
    runs_dir = Path(training_cfg["runs_dir"])
    if not runs_dir.is_absolute():
        runs_dir = REPOSITORY_ROOT / runs_dir
    run_dir = runs_dir / now
    run_dir.mkdir(parents=True, exist_ok=False)
    recorded_training_config = dict(training_cfg)
    recorded_training_config["allow_unverified_folder_labels"] = True
    _write_json(run_dir / "configuration.json", {
        "training_config": recorded_training_config,
        "model_config": model_cfg,
        "pilot_only": True,
        "training_steps": 1,
        "validation_passes": 1,
        "label_status": "unverified_dataset_folder_labels_exploratory_only",
        "patient_level_independence": "unknown_patient_identifiers_unavailable",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "cuda": torch.version.cuda,
        "seed": seed,
        "pilot_batch_size": batch_size,
        "pilot_indices_saved": False,
        "manifest_sha256": _sha256_file(manifest),
        "manifest_rows": len(train_dataset),
    })
    _write_json(run_dir / "metrics.json", {
        "training_batch": train_metrics,
        "validation_pass": validation_metrics,
    })
    print(f"CUDA pilot complete on {torch.cuda.get_device_name(0)}")
    print(f"Single training batch metrics: {train_metrics}")
    print(f"Single validation pass metrics: {validation_metrics}")
    print(f"Pilot record: {run_dir.relative_to(REPOSITORY_ROOT)}")
    print("No final split was created; pilot samples were ephemeral and exact-hash disjoint.")
    return run_dir


def run_full_training(args: argparse.Namespace, configs: tuple[dict, dict, dict, dict]) -> Path:
    data_cfg, pipeline_cfg, model_cfg, training_cfg = configs
    if not args.allow_unverified_folder_labels:
        raise ValueError("Pass --allow-unverified-folder-labels to opt in to exploratory folder targets")
    if not args.train_manifest or not args.validation_manifest:
        raise ValueError("Full training requires separately reviewed --train-manifest and --validation-manifest")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    root = (REPOSITORY_ROOT / data_cfg["dataset_root"]).resolve()
    train_dataset = _build_dataset(root, _manifest_path(args.train_manifest, data_cfg),
                                   training_cfg["train_transforms"], pipeline_cfg,
                                   training_cfg["class_mapping"], True)
    validation_dataset = _build_dataset(root, _manifest_path(args.validation_manifest, data_cfg),
                                        training_cfg["validation_transforms"], pipeline_cfg,
                                        training_cfg["class_mapping"], True)
    assert_manifest_hashes_disjoint(train_dataset, validation_dataset)
    train_loader = create_data_loader(train_dataset, batch_size=int(training_cfg["batch_size"]),
                                      shuffle=True, num_workers=int(training_cfg["num_workers"]),
                                      drop_last=False)
    validation_loader = create_data_loader(validation_dataset,
                                           batch_size=int(training_cfg["batch_size"]),
                                           shuffle=False, num_workers=int(training_cfg["num_workers"]),
                                           drop_last=False)
    model = build_efficientnet_b0(model_cfg, allow_weight_download=args.allow_weight_download)
    runs_dir = Path(training_cfg["runs_dir"])
    if not runs_dir.is_absolute():
        runs_dir = REPOSITORY_ROOT / runs_dir
    recorded_training_config = dict(training_cfg)
    recorded_training_config["allow_unverified_folder_labels"] = True
    return run_two_stage_training(model, train_loader, validation_loader,
                                  config=recorded_training_config, model_config=model_cfg,
                                  device=device, output_root=runs_dir)


def run_experiment(args: argparse.Namespace, configs: tuple[dict, dict, dict, dict]) -> Path:
    """Create a grouped 80/10/10 split, train on train/validation, then test once."""
    data_cfg, pipeline_cfg, model_cfg, training_cfg = configs
    if not args.allow_unverified_folder_labels:
        raise ValueError("Pass --allow-unverified-folder-labels to opt in to exploratory folder targets")
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; experiment was not started")

    root = (REPOSITORY_ROOT / data_cfg["dataset_root"]).resolve()
    manifest = _manifest_path(args.manifest, data_cfg)
    runs_dir = Path(training_cfg["runs_dir"])
    if not runs_dir.is_absolute():
        runs_dir = REPOSITORY_ROOT / runs_dir
    run_dir = runs_dir / datetime.now(timezone.utc).strftime("experiment-%Y%m%dT%H%M%S.%fZ")
    run_dir.mkdir(parents=True, exist_ok=False)
    split_dir = run_dir / "partitions"
    split_info = create_three_way_splits(
        manifest, split_dir, class_mapping=training_cfg["class_mapping"],
        seed=int(training_cfg["seed"]),
    )
    print("Created exact-hash-grouped 80/10/10 partitions (folder targets remain unverified):", flush=True)
    for name, detail in split_info["partitions"].items():
        print(f"  {name}: rows={detail['rows']}, groups={detail['groups']}, "
              f"class_rows={detail['class_rows']}, class_groups={detail['class_groups']}", flush=True)

    effective_training = dict(training_cfg)
    effective_training["allow_unverified_folder_labels"] = True
    effective_training["batch_size"] = 8
    checkpoint_root = run_dir / "checkpoints"
    checkpoint_root.mkdir()
    effective_training["checkpoint_dir"] = str(checkpoint_root)
    recorded = {
        "exploratory_results_only": True,
        "label_status": "unverified_dataset_folder_labels_exploratory_only",
        "patient_level_independence": "unknown_patient_identifiers_unavailable",
        "requested_paper_batch_size": training_cfg["batch_size"],
        "initial_runtime_batch_size": 8,
        "fallback_sequence": [8, 4, 2],
        "training_config_effective": effective_training,
        "model_config": model_cfg,
        "split": split_info,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "cuda": torch.version.cuda,
        "python": sys.version,
        "dependencies": {name: _package_version(name) for name in
                         ("Pillow", "pandas", "numpy", "pytest", "torch", "torchvision", "scikit-learn")},
        "seed": int(training_cfg["seed"]),
    }
    _write_json(run_dir / "run_configuration.json", recorded)

    # Only train and validation are constructed for model fitting/selection.
    train_dataset = _build_dataset(root, split_dir / "train.csv", training_cfg["train_transforms"],
                                   pipeline_cfg, training_cfg["class_mapping"], True)
    validation_dataset = _build_dataset(root, split_dir / "validation.csv",
                                        training_cfg["validation_transforms"], pipeline_cfg,
                                        training_cfg["class_mapping"], True)
    assert_manifest_hashes_disjoint(train_dataset, validation_dataset)
    train_loader = create_data_loader(train_dataset, batch_size=8, shuffle=True,
                                      num_workers=int(training_cfg["num_workers"]), drop_last=False)
    validation_loader = create_data_loader(validation_dataset, batch_size=8, shuffle=False,
                                           num_workers=int(training_cfg["num_workers"]), drop_last=False)
    model = build_efficientnet_b0(model_cfg, allow_weight_download=args.allow_weight_download)
    training_run = run_two_stage_training(
        model, train_loader, validation_loader, config=effective_training,
        model_config=model_cfg, device=device, output_root=run_dir / "training",
    )

    # Test data is loaded only after training and validation-based checkpoint selection finish.
    training_record = json.loads((training_run / "configuration.json").read_text(encoding="utf-8"))
    checkpoint_path = Path(training_record["best_validation_checkpoint"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    del train_loader, validation_loader, train_dataset, validation_dataset
    if device.type == "cuda":
        torch.cuda.empty_cache()
    test_dataset = _build_dataset(root, split_dir / "test.csv", training_cfg["validation_transforms"],
                                  pipeline_cfg, training_cfg["class_mapping"], True)
    # The split files are checked as a three-way set before test inference.
    train_check = _build_dataset(root, split_dir / "train.csv", training_cfg["validation_transforms"],
                                 pipeline_cfg, training_cfg["class_mapping"], True)
    validation_check = _build_dataset(root, split_dir / "validation.csv",
                                      training_cfg["validation_transforms"], pipeline_cfg,
                                      training_cfg["class_mapping"], True)
    assert_three_manifest_hashes_disjoint(train_check, validation_check, test_dataset)
    del train_check, validation_check

    test_batch_size = 8
    test_metrics = None
    test_predictions = None
    oom_fallbacks: list[str] = []
    while test_batch_size >= 2:
        test_loader = create_data_loader(test_dataset, batch_size=test_batch_size, shuffle=False,
                                         num_workers=int(training_cfg["num_workers"]), drop_last=False)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        try:
            test_metrics, test_predictions = predict_with_details(
                model, test_loader, device,
                positive_class_index=int(training_cfg["positive_class_index"]),
                threshold=float(training_cfg["probability_threshold"]),
            )
            break
        except RuntimeError as exc:
            if device.type != "cuda" or not ("out of memory" in str(exc).lower()) or test_batch_size == 2:
                raise
            oom_fallbacks.append(f"batch_size={test_batch_size}: {exc}")
            del test_loader
            torch.cuda.empty_cache()
            test_batch_size = 4 if test_batch_size == 8 else 2
    if test_metrics is None or test_predictions is None:
        raise RuntimeError("Held-out test evaluation did not complete")
    test_metrics.update({
        "exploratory_results_only": True,
        "label_status": "unverified_dataset_folder_labels_exploratory_only",
        "class_supports": {"0": test_metrics["support"]["class_0"],
                            "1": test_metrics["support"]["class_1"]},
        "auc_defined": test_metrics["roc_auc"] is not None,
        "effective_batch_size": test_batch_size,
        "cuda_memory": _cuda_memory_record(device),
        "oom_fallbacks": oom_fallbacks,
        "checkpoint_selected_by": "validation_loss_only",
    })
    _write_json(run_dir / "test_metrics.json", test_metrics)
    prediction_path = run_dir / "test_predictions.csv"
    with prediction_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(test_predictions[0]))
        writer.writeheader()
        writer.writerows(test_predictions)
    recorded["training_run"] = str(training_run.relative_to(REPOSITORY_ROOT))
    recorded["best_checkpoint"] = str(checkpoint_path.relative_to(REPOSITORY_ROOT))
    recorded["test_metrics_file"] = "test_metrics.json"
    recorded["test_predictions_file"] = "test_predictions.csv"
    _write_json(run_dir / "run_configuration.json", recorded)
    print("Held-out test evaluation complete; no test metrics were used for model selection.", flush=True)
    print(json.dumps(test_metrics, indent=2), flush=True)
    print(f"Experiment artifacts: {run_dir}", flush=True)
    return run_dir


def _package_version(name: str) -> str | None:
    from importlib import metadata
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    pilot = subparsers.add_parser("pilot", help="one CUDA training batch plus one validation pass")
    pilot.add_argument("--batch-size", type=int, default=None,
                       help="even batch size, default 2 for 4 GB GPUs")
    train = subparsers.add_parser("train", help="run the full two-stage schedule on reviewed manifests")
    train.add_argument("--train-manifest", required=True)
    train.add_argument("--validation-manifest", required=True)
    train.add_argument("--device", default="cuda")
    experiment = subparsers.add_parser("experiment", help="create grouped 80/10/10 split, train, then test once")
    experiment.add_argument("--manifest", default="reports/image_manifest.csv")
    experiment.add_argument("--allow-unverified-folder-labels", action="store_true",
                            help="explicitly opt in to exploratory, unverified folder targets")
    experiment.add_argument("--allow-weight-download", action="store_true",
                            help="allow torchvision to fetch official ImageNet EfficientNetB0 weights")
    for command in (pilot, train):
        command.add_argument("--allow-unverified-folder-labels", action="store_true",
                             help="explicitly opt in to exploratory, unverified folder targets")
        command.add_argument("--allow-weight-download", action="store_true",
                             help="allow torchvision to fetch official ImageNet EfficientNetB0 weights")
    args = parser.parse_args()
    configs = _load_configs()
    if args.command == "pilot":
        run_pilot(args, configs)
    elif args.command == "train":
        output = run_full_training(args, configs)
        print(f"Two-stage training run complete: {output}")
    else:
        output = run_experiment(args, configs)
        print(f"Exploratory experiment complete: {output}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
