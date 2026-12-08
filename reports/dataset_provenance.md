# Dataset provenance and label reliability

## Findings from this repository and dataset

The project brief names *AI-guided personalized predictions on myopia progression and interventions* as inspiration, but the repository README itself does not name or cite that paper. The data configuration points to `archive/IMAGES`. The README, configuration, previous audit reports, and other repository documentation contain no original dataset name, source URL, download record, dataset citation, or license for these images.

The inspected directory contains 124,794 readable 224×224 RGB fundus photographs: 63,294 files under `Myopia_images` and 61,500 under `Normal_images`. Exact SHA-256 analysis found 54,499 unique hashes in `Myopia_images` and 61,500 in `Normal_images`; 8,795 two-copy groups (17,590 files) occur within `Myopia_images`, and no exact duplicate group crosses the two observed folders. Retaining one file per exact hash would leave 115,999 files. Details are in [`duplicate_analysis.md`](./duplicate_analysis.md) and the [`image_manifest.csv`](./image_manifest.csv).

The only observed annotation is the folder organization. No annotation table or clinical/longitudinal metadata was found. Neither folder label has a documented clinical definition, measurement threshold, annotator, or quality-control procedure in the repository. Treat both as provisional folder-derived labels, not verified clinical truth.

Targeted public web searches for the exact folder names and sample filename conventions did not identify a matching original dataset record. This is not proof that no public source exists; provenance remains unresolved. No source dataset count or class count is available in local documentation, so a source-versus-local count reconciliation cannot be made.

## Relationship to the cited research paper

The article [“AI-guided personalized predictions on myopia progression and interventions”](https://www.nature.com/articles/s41746-025-02308-4) reports longitudinal refractive records from Wenzhou Medical University and Dazhou Central Hospital, plus an investigator-initiated trial. It describes patient-linked visits with age, visit date, refraction, and available axial-length measurements. The authors state that the model uses demographic and prior clinical measurements and does not use fundus photographs as model inputs. Dataset access is restricted to use permitted by participants.

Those facts do not establish that `archive/IMAGES` came from the paper or its cohorts. The local files are images with folder names; the paper describes restricted longitudinal clinical records and does not publish corresponding `Myopia_images` / `Normal_images` folder counts. The paper states its model does not use fundus photographs as inputs. The article is a research inspiration, not verified provenance for this image dataset. Its participant/record counts should not be compared directly with this repository's image counts. The article's own publication license does not establish reuse permission for these separately supplied image files.

## Source, license, and label status

| Item | Finding |
|---|---|
| Original dataset name | Not recorded or independently identified |
| Source URL / download record | Not present |
| Source publication for these images | Not identified |
| License / permission for these image files | Unknown; obtain and retain the original source terms before redistribution or external use |
| `Myopia_images` label definition | Unknown; folder name only |
| `Normal_images` label definition | Unknown; folder name only |
| Clinical verification / annotator / quality control | Not documented |
| Patient IDs, visit dates, SE, AL, interventions | Not found in the inspected directory |

## Decision before modeling

Do not claim a clinically validated myopia-versus-normal classification target from folder names alone. Obtain the dataset citation, version, license/permission, label protocol and patient-level linkage from whoever supplied the files. Reconcile the class counts against that source and investigate the exact-duplicate findings in [`duplicate_analysis.md`](./duplicate_analysis.md). Do not use the 2026 progression paper as evidence that these images contain longitudinal progression labels.
