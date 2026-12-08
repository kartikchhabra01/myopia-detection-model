# Dataset audit

- Dataset root: `IMAGES`
- Files: 124,794
- Total size: 5.59 GiB
- Images: 124,794
- Unreadable images: 0
- Exact duplicate groups: 8,795 (17,590 files in those groups)
- Metadata files: 0

## Extensions

| Extension | Count |
|---|---:|
| `.jpg` | 16,748 |
| `.png` | 108,046 |

## Image properties

- Formats: `{'PNG': 108046, 'JPEG': 16748}`
- Dimensions: `{'224x224': 124794}`
- Color modes: `{'RGB': 124794}`

## Observed directory organization

| Directory | Files |
|---|---:|
| `Myopia_images` | 63,294 |
| `Normal_images` | 61,500 |

These observed folder names are not verified clinical labels.

## Clinical metadata availability

| Field | Present by column-name heuristic |
|---|---|
| patient_id | No |
| examination_date | No |
| age | No |
| spherical_equivalent | No |
| axial_length | No |
| intervention | No |

Column-name matches are heuristic and do not validate meaning, quality, linkage, or units. Metadata values, source paths, and identifiers are not included.

## Interpretation

Directory names and filename patterns are unverified conventions; labels are not treated as validated annotations.

Representative images visually show retinal fundus photographs with retinal vessels and optic discs; this supports fundus modality for inspected samples. The dataset's source and clinical provenance still need verification.

Longitudinal progression prediction requires validated patient linkage, dates, and repeated SE/AL outcomes; availability was not established by image organization.

No training or raw-data modifications were performed.
