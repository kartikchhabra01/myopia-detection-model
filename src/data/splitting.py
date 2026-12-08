"""Deterministic exact-hash-grouped three-way manifest splitting."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


PARTITIONS = ("train", "validation", "test")
DEFAULT_PROPORTIONS = {"train": 0.8, "validation": 0.1, "test": 0.1}


def create_three_way_splits(
    manifest_path: Path | str,
    output_dir: Path | str,
    *,
    class_mapping: dict[str, int],
    seed: int,
    proportions: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Write split CSVs, assigning every exact SHA-256 group as one unit.

    The mapping is based on folder names and remains provisional. This function
    creates assignments only; it does not imply patient-level independence.
    """
    source = Path(manifest_path)
    destination = Path(output_dir)
    ratios = dict(proportions or DEFAULT_PROPORTIONS)
    if set(ratios) != set(PARTITIONS) or any(value <= 0 for value in ratios.values()):
        raise ValueError("proportions must provide positive train, validation, and test values")
    total_ratio = sum(ratios.values())
    ratios = {name: value / total_ratio for name, value in ratios.items()}
    if set(class_mapping.values()) != {0, 1}:
        raise ValueError("class_mapping must map the two folder names to 0 and 1")

    with source.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames is None or not {"sha256", "source_folder_name"}.issubset(reader.fieldnames):
            raise ValueError("Manifest requires sha256 and source_folder_name columns")
        fieldnames = list(reader.fieldnames)
        rows = list(reader)
    if not rows:
        raise ValueError("Cannot partition an empty manifest")

    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    group_labels: dict[str, int] = {}
    for row in rows:
        digest = row["sha256"].strip().lower()
        folder = row["source_folder_name"].strip()
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError(f"Malformed SHA-256 in manifest: {digest!r}")
        if folder not in class_mapping:
            raise ValueError(f"Unmapped source folder in manifest: {folder!r}")
        label = class_mapping[folder]
        previous = group_labels.setdefault(digest, label)
        if previous != label:
            raise ValueError(f"Exact hash group has conflicting folder-derived classes: {digest}")
        groups[digest].append(row)

    class_groups: dict[int, list[tuple[str, list[dict[str, str]]]]] = defaultdict(list)
    for digest, members in groups.items():
        class_groups[group_labels[digest]].append((digest, members))

    rng = random.Random(seed)
    assignment: dict[str, str] = {}
    counts: dict[str, Counter[int]] = {name: Counter() for name in PARTITIONS}
    group_counts: dict[str, Counter[int]] = {name: Counter() for name in PARTITIONS}
    for label, class_items in sorted(class_groups.items()):
        rng.shuffle(class_items)
        class_items.sort(key=lambda item: -len(item[1]))
        class_total = sum(len(members) for _, members in class_items)
        targets = {name: class_total * ratios[name] for name in PARTITIONS}
        for digest, members in class_items:
            # Assign the whole group to the partition with the largest remaining
            # image-count deficit for this class; deterministic tie order is fixed.
            partition = max(PARTITIONS, key=lambda name: (targets[name] - counts[name][label],
                                                           -PARTITIONS.index(name)))
            assignment[digest] = partition
            counts[partition][label] += len(members)
            group_counts[partition][label] += 1

    destination.mkdir(parents=True, exist_ok=False)
    for partition in PARTITIONS:
        with (destination / f"{partition}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="raise")
            writer.writeheader()
            writer.writerows(row for row in rows if assignment[row["sha256"].strip().lower()] == partition)

    hash_sets = {name: {digest for digest, target in assignment.items() if target == name}
                 for name in PARTITIONS}
    if any(hash_sets[left] & hash_sets[right]
           for i, left in enumerate(PARTITIONS) for right in PARTITIONS[i + 1:]):
        raise AssertionError("Exact-hash groups crossed generated partitions")
    result: dict[str, Any] = {
        "seed": seed,
        "proportions_target": ratios,
        "assignment_unit": "exact_sha256_group",
        "patient_level_independence": "unknown_patient_identifiers_unavailable",
        "label_status": "unverified_folder_derived_exploratory_only",
        "source_manifest_sha256": _sha256_file(source),
        "source_rows": len(rows),
        "unique_exact_hash_groups": len(groups),
        "hash_disjoint": True,
        "partitions": {
            name: {
                "rows": sum(counts[name].values()),
                "groups": sum(group_counts[name].values()),
                "class_rows": {str(label): counts[name][label] for label in (0, 1)},
                "class_groups": {str(label): group_counts[name][label] for label in (0, 1)},
                "manifest": f"{name}.csv",
                "manifest_sha256": _sha256_file(destination / f"{name}.csv"),
            }
            for name in PARTITIONS
        },
    }
    (destination / "split_config.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
