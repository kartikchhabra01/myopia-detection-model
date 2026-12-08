"""Reproducible two-stage training, validation, metrics, and checkpoints."""

from __future__ import annotations

import hashlib
import copy
import json
import os
import platform
import random
import importlib.metadata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn
from torch.optim import Adam

from src.data.classification import FolderLabelDataset
from src.data.dataset import ManifestImageDataset
from src.models.efficientnet_b0 import EfficientNetB0Classifier


def seed_everything(seed: int, *, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def binary_metrics(
    targets: Iterable[int] | np.ndarray,
    probabilities: Iterable[float] | np.ndarray,
    *,
    threshold: float = 0.5,
    positive_class_index: int = 1,
) -> dict[str, Any]:
    """Calculate binary metrics and a [[TN, FP], [FN, TP]] confusion matrix."""
    y = np.asarray(list(targets) if not isinstance(targets, np.ndarray) else targets, dtype=np.int64).reshape(-1)
    p = np.asarray(list(probabilities) if not isinstance(probabilities, np.ndarray) else probabilities,
                   dtype=np.float64).reshape(-1)
    if y.size == 0 or y.size != p.size:
        raise ValueError("targets and probabilities must be non-empty and have equal length")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("binary targets must be 0/1 and probabilities must be finite in [0, 1]")
    if positive_class_index not in (0, 1) or not 0.0 <= threshold <= 1.0:
        raise ValueError("positive_class_index must be 0 or 1 and threshold must be in [0, 1]")
    positive_scores = p if positive_class_index == 1 else 1.0 - p
    positive_targets = y == positive_class_index
    predicted_positive = positive_scores >= threshold
    tp = int(np.sum(positive_targets & predicted_positive))
    fp = int(np.sum(~positive_targets & predicted_positive))
    fn = int(np.sum(positive_targets & ~predicted_positive))
    tn = int(np.sum(~positive_targets & ~predicted_positive))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    auc = _binary_auc(positive_targets.astype(np.int8), positive_scores)
    predicted_labels = np.where(predicted_positive, positive_class_index, 1 - positive_class_index)
    confusion = [[int(np.sum((y == true) & (predicted_labels == pred)))
                  for pred in (0, 1)] for true in (0, 1)]
    per_class: dict[str, dict[str, float | int]] = {}
    for label in (0, 1):
        class_tp = int(np.sum((y == label) & (predicted_labels == label)))
        class_fp = int(np.sum((y != label) & (predicted_labels == label)))
        class_fn = int(np.sum((y == label) & (predicted_labels != label)))
        class_precision = class_tp / (class_tp + class_fp) if class_tp + class_fp else 0.0
        class_recall = class_tp / (class_tp + class_fn) if class_tp + class_fn else 0.0
        class_f1 = (2 * class_precision * class_recall / (class_precision + class_recall)
                    if class_precision + class_recall else 0.0)
        per_class[str(label)] = {
            "precision": class_precision,
            "recall": class_recall,
            "f1": class_f1,
            "support": int(np.sum(y == label)),
        }
    return {
        "accuracy": (tp + tn) / y.size,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc,
        "positive_class_index": positive_class_index,
        "probability_threshold": threshold,
        "confusion_matrix": confusion,
        "confusion_matrix_labels": [0, 1],
        "per_class": per_class,
        "macro_avg": {
            metric: float(np.mean([per_class[str(label)][metric] for label in (0, 1)]))
            for metric in ("precision", "recall", "f1")
        },
        "support": {"class_0": int(np.sum(y == 0)), "class_1": int(np.sum(y == 1))},
    }


def _binary_auc(y: np.ndarray, scores: np.ndarray) -> float | None:
    positives = int(y.sum())
    negatives = int(y.size - positives)
    if not positives or not negatives:
        return None
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores, sorted_y = scores[order], y[order]
    tpr = [0.0]
    fpr = [0.0]
    tp = fp = 0
    cursor = 0
    while cursor < y.size:
        end = cursor + 1
        while end < y.size and sorted_scores[end] == sorted_scores[cursor]:
            end += 1
        tp += int(sorted_y[cursor:end].sum())
        fp += int(end - cursor - sorted_y[cursor:end].sum())
        tpr.append(tp / positives)
        fpr.append(fp / negatives)
        cursor = end
    return float(sum((fpr[i + 1] - fpr[i]) * (tpr[i + 1] + tpr[i]) / 2
                     for i in range(len(fpr) - 1)))


def train_one_epoch(
    model: nn.Module,
    loader: Iterable[dict[str, Any]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    positive_class_index: int = 1,
    threshold: float = 0.5,
) -> dict[str, Any]:
    model.train()
    criterion = nn.BCELoss()
    losses: list[float] = []
    targets: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=device.type == "cuda")
        target = batch["target"].to(device, dtype=torch.float32, non_blocking=device.type == "cuda")
        optimizer.zero_grad(set_to_none=True)
        output = model(images)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().item()))
        targets.append(target.detach().cpu().numpy())
        probabilities.append(output.detach().cpu().numpy())
    if not losses:
        raise ValueError("training loader produced no batches")
    result = binary_metrics(np.concatenate(targets), np.concatenate(probabilities),
                            positive_class_index=positive_class_index, threshold=threshold)
    result["loss"] = float(np.mean(losses))
    return result


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: Iterable[dict[str, Any]],
    device: torch.device,
    *,
    positive_class_index: int = 1,
    threshold: float = 0.5,
) -> dict[str, Any]:
    model.eval()
    criterion = nn.BCELoss()
    total_loss = 0.0
    count = 0
    targets: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=device.type == "cuda")
        target = batch["target"].to(device, dtype=torch.float32, non_blocking=device.type == "cuda")
        output = model(images)
        total_loss += float(criterion(output, target).item()) * target.numel()
        count += target.numel()
        targets.append(target.cpu().numpy())
        probabilities.append(output.cpu().numpy())
    if not count:
        raise ValueError("validation loader produced no samples")
    result = binary_metrics(np.concatenate(targets), np.concatenate(probabilities),
                            positive_class_index=positive_class_index, threshold=threshold)
    result["loss"] = total_loss / count
    return result


def assert_manifest_hashes_disjoint(train_dataset: FolderLabelDataset,
                                    validation_dataset: FolderLabelDataset) -> None:
    """Reject exact duplicate leakage between supplied train/validation manifests."""
    train_base = _manifest_dataset(train_dataset)
    val_base = _manifest_dataset(validation_dataset)
    train_hashes = {record.sha256 for record in train_base.records}
    val_hashes = {record.sha256 for record in val_base.records}
    overlap = train_hashes & val_hashes
    if overlap:
        raise ValueError(f"Exact-hash groups cross train/validation manifests ({len(overlap)} hashes)")


def run_two_stage_training(
    model: EfficientNetB0Classifier,
    train_loader: Iterable[dict[str, Any]],
    validation_loader: Iterable[dict[str, Any]],
    *,
    config: dict[str, Any],
    model_config: dict[str, Any],
    device: torch.device,
    output_root: Path,
) -> Path:
    """Run the configured full schedule; caller must provide reviewed manifests."""
    if not config.get("allow_unverified_folder_labels", False):
        raise ValueError("Exploratory folder-label training requires explicit opt-in in training.json")
    if not isinstance(train_loader.dataset, FolderLabelDataset) or not isinstance(
        validation_loader.dataset, FolderLabelDataset
    ):
        raise TypeError("Training requires FolderLabelDataset wrappers with explicit label opt-in")
    assert_manifest_hashes_disjoint(train_loader.dataset, validation_loader.dataset)
    if config.get("loss") != "binary_cross_entropy":
        raise ValueError("Only configured binary_cross_entropy loss is supported")
    optimizer_config = config["optimizer"]
    if optimizer_config.get("name") != "Adam":
        raise ValueError("Only the configured Adam optimizer is supported")
    seed_everything(int(config["seed"]), deterministic=bool(config.get("deterministic", True)))
    model.to(device)
    run_dir = output_root / datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%S.%fZ")
    run_dir.mkdir(parents=True, exist_ok=False)
    record = {
        "training_config": config,
        "model_config": model_config,
        "label_status": "unverified_dataset_folder_labels_exploratory_only",
        "patient_level_independence": "unknown_patient_identifiers_unavailable",
        "device": str(device),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "manifests": {
            "train": _manifest_record(train_loader.dataset),
            "validation": _manifest_record(validation_loader.dataset),
        },
        "dependencies": _dependency_versions(),
        "seed_settings": {"seed": int(config["seed"]),
                          "deterministic_cudnn": bool(config.get("deterministic", True))},
        "requested_batch_size_from_paper": 32,
        "initial_runtime_batch_size": int(config["batch_size"]),
    }
    _write_json(run_dir / "configuration.json", record)

    history: list[dict[str, Any]] = []
    global_best_value = float("inf") if config["early_stopping"]["mode"] == "min" else -float("inf")
    global_best_state: dict[str, torch.Tensor] | None = None
    stages = [
        ("initial", config["initial_stage"], model.configure_initial_stage),
        ("fine_tune", config["fine_tune_stage"],
         lambda: model.configure_fine_tuning(int(config["fine_tune_stage"]["unfreeze_last_blocks"]))),
    ]
    early = config["early_stopping"]
    checkpoint_dir = Path(config["checkpoint_dir"])
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = Path.cwd() / checkpoint_dir
    checkpoint_dir = checkpoint_dir / run_dir.name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_checkpoint_path = checkpoint_dir / "efficientnet_b0_best_validation.pt"
    for stage_name, stage_config, configure in stages:
        configure()
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not trainable:
            raise RuntimeError(f"Stage {stage_name} has no trainable parameters")
        optimizer = Adam(
            trainable,
            lr=float(stage_config["learning_rate"]),
            betas=tuple(float(value) for value in optimizer_config["betas"]),
            eps=float(optimizer_config["epsilon"]),
            weight_decay=float(optimizer_config["weight_decay"]),
        )
        mode = str(early["mode"])
        if mode not in {"min", "max"}:
            raise ValueError("early_stopping.mode must be min or max")
        best_value = float("inf") if mode == "min" else -float("inf")
        best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        stale_epochs = 0
        monitor = str(early["monitor"])
        monitor_key = {
            "val_loss": "loss",
            "val_accuracy": "accuracy",
            "val_precision": "precision",
            "val_recall": "recall",
            "val_f1": "f1",
            "val_roc_auc": "roc_auc",
        }.get(monitor, monitor)
        for epoch in range(1, int(stage_config["max_epochs"]) + 1):
            print(f"[{stage_name}] starting epoch {epoch}/{stage_config['max_epochs']} "
                  f"at batch_size={int(config['batch_size'])}", flush=True)
            model_snapshot = {name: tensor.detach().cpu().clone()
                              for name, tensor in model.state_dict().items()}
            optimizer_snapshot = copy.deepcopy(optimizer.state_dict())
            rng_snapshot = _capture_rng_state()
            batch_candidates = _batch_fallbacks(int(config["batch_size"]))
            oom_messages: list[str] = []
            for attempt, batch_size in enumerate(batch_candidates):
                if attempt:
                    model.load_state_dict(model_snapshot)
                    optimizer.load_state_dict(optimizer_snapshot)
                    _restore_rng_state(rng_snapshot)
                    optimizer.zero_grad(set_to_none=True)
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                epoch_train_loader = _loader_with_batch_size(train_loader, batch_size)
                epoch_validation_loader = _loader_with_batch_size(validation_loader, batch_size)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                try:
                    train_metrics = train_one_epoch(
                        model, epoch_train_loader, optimizer, device,
                        positive_class_index=int(config.get("positive_class_index", 1)),
                        threshold=float(config.get("probability_threshold", 0.5)),
                    )
                    val_metrics = evaluate(
                        model, epoch_validation_loader, device,
                        positive_class_index=int(config.get("positive_class_index", 1)),
                        threshold=float(config.get("probability_threshold", 0.5)),
                    )
                    selected_batch_size = batch_size
                    break
                except RuntimeError as exc:
                    if device.type != "cuda" or not _is_cuda_oom(exc) or attempt == len(batch_candidates) - 1:
                        raise
                    oom_messages.append(f"batch_size={batch_size}: {exc}")
                    model.load_state_dict(model_snapshot)
                    optimizer.load_state_dict(optimizer_snapshot)
                    _restore_rng_state(rng_snapshot)
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
            else:
                raise RuntimeError("All configured CUDA batch-size attempts failed")
            memory = _cuda_memory_record(device)
            train_metrics["effective_batch_size"] = selected_batch_size
            train_metrics["cuda_memory"] = memory
            train_metrics["oom_fallbacks"] = oom_messages
            if monitor_key not in val_metrics:
                raise ValueError(f"Unsupported early-stopping monitor: {monitor}")
            monitored_value = val_metrics[monitor_key]
            if monitored_value is None:
                raise ValueError(f"Early-stopping monitor {monitor} is undefined on validation data")
            current = float(monitored_value)
            improved = (current < best_value - float(early["min_delta"]) if mode == "min"
                        else current > best_value + float(early["min_delta"]))
            entry = {"stage": stage_name, "epoch": epoch,
                     "train": train_metrics, "validation": val_metrics}
            history.append(entry)
            if improved:
                best_value = current
                best_state = {name: tensor.detach().cpu().clone()
                              for name, tensor in model.state_dict().items()}
                stale_epochs = 0
                torch.save({"model_state_dict": best_state, "stage": stage_name,
                            "epoch": epoch, "validation_metrics": val_metrics,
                            "record": record}, checkpoint_dir / f"efficientnet_b0_{stage_name}_best.pt")
            else:
                stale_epochs += 1
            global_improved = (current < global_best_value - float(early["min_delta"])
                               if mode == "min" else
                               current > global_best_value + float(early["min_delta"]))
            if global_improved:
                global_best_value = current
                global_best_state = {name: tensor.detach().cpu().clone()
                                     for name, tensor in model.state_dict().items()}
                torch.save({"model_state_dict": global_best_state, "stage": stage_name,
                            "epoch": epoch, "validation_metrics": val_metrics,
                            "record": record}, best_checkpoint_path)
                record["best_validation_checkpoint"] = str(best_checkpoint_path)
                record["best_validation_stage"] = stage_name
                record["best_validation_epoch"] = epoch
            _write_json(run_dir / "metrics.json", {"history": history})
            _write_json(run_dir / "configuration.json", record)
            print(f"[{stage_name}] epoch {epoch}/{stage_config['max_epochs']} "
                  f"batch={selected_batch_size} train_loss={train_metrics['loss']:.5f} "
                  f"val_loss={val_metrics['loss']:.5f} "
                  f"val_accuracy={val_metrics['accuracy']:.4f} "
                  f"peak_allocated_mib={memory.get('peak_allocated_mib')} "
                  f"peak_reserved_mib={memory.get('peak_reserved_mib')}" +
                  (f" fallback={oom_messages}" if oom_messages else ""), flush=True)
            if stale_epochs >= int(early["patience"]):
                break
        if early.get("restore_best_weights", True):
            model.load_state_dict(best_state)
    if global_best_state is None:
        raise RuntimeError("Training ended without a validation-selected checkpoint")
    model.load_state_dict(global_best_state)
    record["best_validation_checkpoint"] = str(best_checkpoint_path)
    record["best_validation_value"] = global_best_value
    _write_json(run_dir / "metrics.json", {"history": history,
                                           "best_checkpoint": str(best_checkpoint_path),
                                           "best_validation_value": global_best_value})
    _write_json(run_dir / "configuration.json", record)
    return run_dir


def predict_with_details(model: nn.Module, loader: Iterable[dict[str, Any]], device: torch.device,
                         *, positive_class_index: int = 1,
                         threshold: float = 0.5) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate a held-out loader and return metrics plus row-level predictions."""
    model.eval()
    targets: list[int] = []
    probabilities: list[float] = []
    details: list[dict[str, Any]] = []
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=device.type == "cuda")
            batch_targets = batch["target"].to(device, dtype=torch.float32,
                                               non_blocking=device.type == "cuda")
            batch_probabilities = model(images).detach().cpu().numpy().reshape(-1)
            target_values = batch_targets.detach().cpu().numpy().astype(int).reshape(-1)
            for path, digest, target, probability in zip(
                batch["relative_image_path"], batch["sha256"], target_values, batch_probabilities
            ):
                positive_score = probability if positive_class_index == 1 else 1.0 - probability
                predicted = (positive_class_index if positive_score >= threshold
                             else 1 - positive_class_index)
                targets.append(int(target))
                probabilities.append(float(probability))
                details.append({"relative_image_path": path, "sha256": digest,
                                "target": int(target), "probability_class_1": float(probability),
                                "predicted_class": predicted,
                                "target_status": "unverified_dataset_folder_label"})
    metrics = binary_metrics(targets, probabilities, threshold=threshold,
                             positive_class_index=positive_class_index)
    metrics["support"] = {"class_0": int(sum(target == 0 for target in targets)),
                          "class_1": int(sum(target == 1 for target in targets))}
    return metrics, details


def assert_three_manifest_hashes_disjoint(train_dataset: FolderLabelDataset,
                                          validation_dataset: FolderLabelDataset,
                                          test_dataset: FolderLabelDataset) -> None:
    datasets = {"train": train_dataset, "validation": validation_dataset, "test": test_dataset}
    hashes = {name: {record.sha256 for record in _manifest_dataset(dataset).records}
              for name, dataset in datasets.items()}
    names = list(datasets)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            overlap = hashes[left] & hashes[right]
            if overlap:
                raise ValueError(f"Exact-hash groups cross {left}/{right} manifests ({len(overlap)} hashes)")


def _dependency_versions() -> dict[str, str | None]:
    result = {}
    for distribution in ("Pillow", "pandas", "numpy", "pytest", "torch", "torchvision", "scikit-learn"):
        try:
            result[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            result[distribution] = None
    return result


def _batch_fallbacks(initial: int) -> list[int]:
    candidates = [initial]
    for size in (4, 2):
        if size < initial and size not in candidates:
            candidates.append(size)
    return candidates


def _loader_with_batch_size(loader: Any, batch_size: int) -> Any:
    from torch.utils.data import DataLoader, RandomSampler
    return DataLoader(loader.dataset, batch_size=batch_size,
                      shuffle=isinstance(loader.sampler, RandomSampler),
                      num_workers=loader.num_workers, drop_last=loader.drop_last,
                      pin_memory=loader.pin_memory)


def _is_cuda_oom(error: RuntimeError) -> bool:
    return "out of memory" in str(error).lower() or "cuda error: memory allocation" in str(error).lower()


def _capture_rng_state() -> dict[str, Any]:
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _cuda_memory_record(device: torch.device) -> dict[str, float | None]:
    if device.type != "cuda":
        return {"allocated_mib": None, "peak_allocated_mib": None,
                "reserved_mib": None, "peak_reserved_mib": None}
    mib = 1024 ** 2
    return {"allocated_mib": torch.cuda.memory_allocated(device) / mib,
            "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / mib,
            "reserved_mib": torch.cuda.memory_reserved(device) / mib,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / mib}


def _manifest_dataset(dataset: FolderLabelDataset) -> ManifestImageDataset:
    current: Any = dataset
    while not isinstance(current, ManifestImageDataset):
        if not hasattr(current, "dataset"):
            raise TypeError("Could not locate ManifestImageDataset beneath loader dataset")
        current = current.dataset
    return current


def _manifest_record(dataset: FolderLabelDataset) -> dict[str, Any]:
    manifest_dataset = _manifest_dataset(dataset)
    digest = hashlib.sha256()
    with manifest_dataset.manifest_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "manifest_sha256": digest.hexdigest(),
        "rows": len(manifest_dataset),
        "unique_exact_hash_groups": len(manifest_dataset.exact_hash_groups),
        "label_status": "unverified_dataset_folder_label",
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(temp_path, path)
