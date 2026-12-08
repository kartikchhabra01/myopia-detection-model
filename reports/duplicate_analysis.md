# Exact duplicate analysis

Duplicate identity is determined by exact SHA-256 equality of complete file bytes. Perceptual similarity was not assessed.

- Images indexed: 124,794
- Distinct SHA-256 hashes overall: 115,999
- Exact duplicate groups: 8,795
- Images removed by retaining one file per exact group: 8,795
- Images remaining under that rule: 115,999

## Group relationship

| Relationship | Groups |
|---|---:|
| within_one_class | 8,795 |

All exact duplicate groups occur within a single observed folder; none cross between `Myopia_images` and `Normal_images`.

## Counts by observed source folder

| Source folder | Files | Distinct hashes within folder | Files participating in duplicate groups |
|---|---:|---:|---:|
| `Myopia_images` | 63,294 | 54,499 | 17,590 |
| `Normal_images` | 61,500 | 61,500 | 0 |

Folder names are observed organization only; any folder-derived label remains provisional and unverified.

## Reproducible group details

The complete per-group table is in [`duplicate_groups.csv`](./duplicate_groups.csv). It records each group ID, SHA-256, copy count, class relationship, and copies per observed folder. The row-level image mapping is in [`image_manifest.csv`](./image_manifest.csv).

## Split leakage and recommended handling

If exact copies are assigned to different partitions, evaluation can be inflated because a test image may be byte-identical to a training image. After label provenance is resolved, keep every exact-hash group wholly within one partition. For any cross-folder duplicate groups, resolve the label conflict from documented source records before splitting.
Patient IDs are absent. Grouping by exact image hash prevents duplicate-image leakage but does not establish patient independence: distinct images may belong to the same person, eye, or visit. If patient linkage is later obtained, make split groups that join all images sharing either a patient ID or an exact-hash group, then keep each connected group in one partition. Until then, do not claim patient-independent validation or create final train/validation/test splits.

No image files were changed or removed.
