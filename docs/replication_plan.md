# EfficientNetB0 myopia-image classification replication plan

**Status after Task 10: one exploratory, exact-hash-grouped three-way EfficientNetB0 run completed, including a held-out image-level test evaluation.** Folder-derived targets remain unverified and patient-level independence is unknown. This plan concerns the paper's two-class fundus-image classification experiment. It is not a plan for longitudinal myopia progression prediction.

## Reference study and intended scope

Giffari Ilham Laksono and Sri Winarno, “Myopia Identification by Fundus Photo Image Classification Using Convolutional Neural Network,” *Journal of Applied Informatics and Computing*, vol. 9, no. 5, October 2025, pp. 2801–2806. The paper's Table II identifies the source as Kaggle's [Myopia Image Dataset](https://www.kaggle.com/datasets/kellysanderson/myopia-image-dataset). The supplied Kaggle card screenshot has the same title, class descriptions, and folder counts as the local audit, and displays Apache 2.0. Record and verify the exact Kaggle revision and license terms before a run or redistribution; the screenshot alone does not identify the revision of this local copy.

The intended target, if approved, is the dataset's directory-derived `Myopia` versus `Normal` image class. It is not a new clinical diagnosis label. No patient or eye linkage is available, so this is image-level classification with unknown patient independence.

## Paper configuration

| Setting | Paper specification | Status and implementation decision needed |
|---|---|---|
| Base model | EfficientNetB0, pretrained; page 5 specifies ImageNet pretraining | Explicit. In the PyTorch environment, record the exact torchvision ImageNet weight enum/version and checkpoint checksum. Framework weights and preprocessing may not be identical to TensorFlow's. |
| Input | 224×224×3 | Explicit. Use RGB, 224×224. |
| Optimizer | Adam | Explicit. Adam epsilon, betas, weight decay, and other defaults are not given; choose and record them. |
| Initial learning rate | “Default (0.001)” | Explicit value: 1e-3. |
| Fine-tuning learning rate | 1e-5 | Explicit value. |
| Loss and output | Binary cross-entropy; sigmoid | Explicit. Fix the positive class and probability threshold in advance; paper's class mapping is `myopia = 0`, `normal = 1`, so threshold and metric positive-class convention must be reconciled/documented. |
| Classification head | Page 9 conclusion describes global average pooling, a dense layer, dropout, sigmoid; Table I states 128-unit ReLU dense, dropout 0.5 and 0.3 | Components and rates are explicit across pages 4 and 9. Dropout placement/order and final output dimension should be implemented and recorded; proposed head is GAP → dropout 0.5 → dense 128/ReLU → dropout 0.3 → dense 1/sigmoid. |
| Batch size | 32 | Explicit. |
| Training duration | Up to 20 initial epochs and up to 10 fine-tuning epochs | Explicit maximum epoch counts. Early stopping can end either phase earlier. |
| Fine-tuning | Unfreeze “several” / a portion of EfficientNet layers, then continue at 1e-5 | Strategy and LR explicit; number and identity of trainable layers, batch-normalization behavior, and whether the head is frozen are unspecified. Choose a fixed layer boundary and record it. |
| Augmentation | Flip, rotate, zoom; page 6 says horizontal flip, rotation up to 10%, zoom up to 10% on the training data | Augmentation types and quoted amounts are explicit on page 6. Exact operator semantics, probabilities, interpolation, fill mode, and random distributions are not. Define them explicitly. Do not augment validation/test data. |
| Resize/normalization | 224×224 and “normalized”; batched and prefetched | Resize and normalization intent are explicit. Numeric pixel range/channel mean and standard deviation, interpolation, and operation order are not. Select a documented PyTorch/ImageNet-compatible preprocessing procedure; record it as an implementation choice and framework deviation. |
| Data loader | TensorFlow `image_dataset_from_directory`, automatic alphabetical folder labels, batching and prefetch | Explicit in pages 4–6. The local implementation is PyTorch and manifest-backed, so loader implementation necessarily differs. Paper states myopia=0 and normal=1 (page 6); validate this mapping explicitly rather than relying on implicit sort order. |
| Early stopping | EarlyStopping | Explicit callback exists; monitor, mode, patience, min_delta, restore-best-weights and checkpoint rules are not specified. Set and record these. |
| Metrics | Accuracy, precision, recall, F1 and AUC in page 6; classification report and confusion matrix in results | Metric names are explicit. AUC's numeric value, averaging, ROC definition, class-positive convention, threshold selection, and exact confusion-matrix normalization are not reported. Reproduce standard definitions and state them. |

The paper's pages 5–6 describe normalization but do not state a formula. An implementation must not silently claim bit-for-bit preprocessing equivalence across TensorFlow and torchvision. The proposed settings above are a reproducible interpretation, not recovered source code.

## Dataset identity and 45-image discrepancy

The paper gives 124,749 total images in its abstract, section II.B, and Table II. The same page reports 63,294 Myopia and 61,500 Normal images; these sum to 124,794. The local audit and supplied Kaggle screenshot each report 124,794 with the same two class counts. The difference is 45 images. No explanation is present in the paper or reviewed repository evidence; do not attribute it to filtering, versioning, or a typographical error without additional evidence.

The local audit counts 124,794 readable 224×224 RGB images. Its exact-hash report finds 115,999 distinct files/hashes and 8,795 two-copy groups (17,590 files). All exact groups are within the observed Myopia folder; none crosses folders. Myopia has 54,499 unique hashes among 63,294 files, and Normal has 61,500 unique hashes among 61,500 files. Counts and percentages are image/file counts and must not be interpreted as patient prevalence.

Before implementation, preserve the Kaggle page/revision metadata, download date, source archive checksum if available, and terms applicable to the local copy. Compare local files against the chosen source revision when feasible. The source class counts match the local folder counts but this is not proof each local file originated from that precise revision.

## What the paper reports about splitting

The abstract says 80% training and 20% testing. Page 5 section III.A says the dataset was manually separated into `train` and `val` folders. Page 6 calls `val` the “testing (validation)” dataset, states it is used during training to monitor validation metrics and early stopping, then says the model is evaluated on that same set after training. Page 6 section III.D again calls the evaluation an 80/20 train-test split.

The reviewed paper does not document a separate third validation set and untouched test set. Its narrative appears to use the validation/holdout set for early stopping and final reported evaluation, which means the final metric is not documented as an untouched test estimate. It also omits the randomization method/seed, stratification method, exact files in each directory, patient grouping, and any duplicate checks. The assignment is described as manual, but no reproducible split manifest is published in the paper.

## Proposed defensible split protocol (not yet created)

1. Confirm the intended folder-to-target mapping from the source card and paper. Preserve the target name as dataset-provided and unverified; do not claim clinical label validation.
2. Construct indivisible groups from each manifest SHA-256. A group must be assigned wholly to one partition. Review class conflicts, although none were found among local exact hashes.
3. Create an outer group-stratified assignment with approximately 80% of exact-hash groups in a development pool and 20% in a final held-out test pool. Stratify at group level where possible and record actual image and group counts per class.
4. From the development pool, reserve approximately 10% of that pool as validation (about 8% of all groups); use the rest for training (about 72% overall). Use validation for early stopping and any model selection, and evaluate the test set only once after choices are frozen. These are target proportions, not assignments; group sizes may make exact percentages impossible.
5. Save a relative-path assignment manifest with partition names and hash/group IDs, along with seed, code version, and a validation record that all SHA-256 sets are pairwise disjoint. Do not put absolute machine-specific paths into that artifact.
6. Because patient/eye IDs are absent, explicitly label this a hash-grouped image split with unknown patient overlap. Do not call it patient-independent. If patient IDs are later obtained, combine patient/eye grouping with exact-hash links and split connected groups.

This proposed 72/8/20 train/validation/test protocol is a documented methodological improvement to create an untouched test set, not a faithful reconstruction of the paper's ambiguously described reuse of `val`. A separate method-comparison run using the paper's 80/20 arrangement could only be described as a reproduction attempt, with its validation/test reuse limitation made explicit. No partition should be generated before the evidence and protocol are reviewed.

## Reported results on pages 6–7

The abstract reports 97% accuracy. Page 7 Figure 6 reports:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal | 0.96 | 0.99 | 0.97 | 12,660 |
| Myopia | 0.99 | 0.96 | 0.97 | 12,300 |
| Overall accuracy |  |  | 0.97 | 24,960 |
| Macro average | 0.97 | 0.97 | 0.97 | 24,960 |
| Weighted average | 0.97 | 0.97 | 0.97 | 24,960 |

Page 7 Figure 7 confusion matrix, rows true labels and columns predicted labels:

| True \ Predicted | Normal | Myopia |
|---|---:|---:|
| Normal | 12,491 | 169 |
| Myopia | 474 | 11,826 |

The prose names AUC, but no numeric AUC appears in the reviewed result figures. The curves and reported metrics cannot be reproduced solely from these rounded summaries. A new model achieving 97% on a different group split would not verify the published result.

## Reproduction versus independent validation

**Method reproduction** means implementing the documented architecture, optimizer, training phases, image size, augmentation types, and evaluation approach as closely as available evidence allows, with every missing choice recorded. It is not a guarantee of matching weights or scores. Missing split membership/seed and unspecified preprocessing, fine-tuning boundary, callback settings, metric definitions, and the total-count discrepancy prevent exact replay from this paper alone.

**Independent validation** asks whether performance generalizes to images not used in training or model selection, preferably with patient-level separation and external data. The paper does not establish patient independence and describes its `val` set as both early-stopping data and final evaluation. Our proposed group-aware, untouched test improves evaluation hygiene but departs from the described paper split. A real patient-independent or clinical validation requires patient IDs/reference-standard labels and ideally an external cohort.

## Reproducibility record for the eventual run

Before training, record: paper citation and exact source URL; Kaggle dataset revision/date and license evidence; local archive and manifest checksums; source-to-local count reconciliation status; provisional class mapping; duplicate group counts and hash-disjoint split check; all split relative paths and seed; Python, PyTorch, torchvision, Pillow and CUDA/driver versions; GPU model; exact ImageNet weights; pixel scaling/normalization, resize/interpolation and augmentation definitions; model head and fine-tuning boundary; Adam parameters; loss and positive-class convention; early-stopping monitor/patience/checkpoint policy; epoch/batch settings; metric formulas/threshold and AUC convention; code revision; and saved checkpoints/logs.

## Implemented infrastructure and remaining blockers

Implemented in the repository: torchvision EfficientNetB0 with the ImageNet `IMAGENET1K_V1` weight enum and specified head, two training stages, configurable validation-based early stopping and checkpoints, binary metrics (including per-class precision/recall/F1, ROC-AUC, and a fixed-label-order confusion matrix), seed handling, and configuration/metrics records. Full-run records include train/validation manifest SHA-256 digests. Folder-derived targets require the `--allow-unverified-folder-labels` command-line opt-in. The pilot selects ephemeral class-balanced exact-hash groups and performs one optimizer step plus one validation pass; its assignments are not saved as final partitions. A full run accepts separate train and validation manifest files and rejects exact SHA-256 overlap.

The selected implementation defaults are: ImageNet mean/std normalization; ±10-degree random affine rotation (an explicit interpretation of the paper's “up to 10%”); zoom scale 0.9–1.1; horizontal flip probability 0.5; Adam betas (0.9, 0.999), epsilon 1e-8 and weight decay 0; the last two EfficientNet feature blocks unfrozen in fine-tuning; frozen BatchNorm statistics in frozen blocks; early stopping on minimum validation BCE loss with patience 3, min_delta 0, and best weights restored; threshold 0.5; positive class index 1 (`Normal` under the configured map); deterministic seed 42; and batch size 2 for the CUDA pilot. These choices fill gaps in the article and are not claimed to be the authors' exact code. The full configured batch remains 32 per the paper and may exceed available GPU memory.

The official torchvision ImageNet checkpoint is now present in the local torch cache (`efficientnet_b0_rwightman-7f5810bc.pth`). The model builder refuses an implicit fetch; pass `--allow-weight-download` only if the checkpoint is absent and an explicit official download is intended. A prior pilot artifact records torchvision `IMAGENET1K_V1`, CUDA 13.0, torch `2.14.1+cu130`, torchvision `0.29.1+cu130`, the RTX 3050 Laptop GPU, one training step and one validation pass. This is evidence of a smoke pilot, not a full training run.

## Task 9 readiness audit (2026-10-20)

The existing pilot artifact is `artifacts/runs/pilot-20261019T183252.784682Z/`. Its configuration records a 2-image pilot batch, unverified folder-derived targets, one training step, one validation pass, and the CUDA device. The implementation moves the model and batches to the selected device, computes the training loss, calls `backward()` and `optimizer.step()`, then evaluates the validation batch under inference mode. The artifact's one-step/one-pass record and separate train/validation metrics support that this was a real CUDA smoke path; no pilot was rerun during this audit.

The smoke metrics are internally consistent with two examples per phase (one per configured class): accuracy 0.5 and the displayed confusion matrix has one correct positive and one false positive. Precision, recall, and F1 are for configured positive class 1. ROC-AUC is reported as 1.0, but with only two examples it has no useful performance interpretation. The configuration marks `pilot_only: true`, but `metrics.json` itself has no explicit non-evaluative warning and the artifact does not save per-example probabilities, so those metrics cannot be independently recomputed from the artifact. Treat every pilot score as a pipeline diagnostic only.

The existing data-pipeline/training guard rejects any exact SHA-256 overlap between supplied training and validation manifests, and duplicate groups are generated from exact hashes. Therefore, the current two-way guard can enforce hash disjointness for those two inputs. However, the full training interface currently accepts only train and validation manifests: it neither accepts a separately held-out test manifest nor provides a final test-only evaluation path. Validation loss controls early stopping and checkpoint selection, and the current training routine does not consume test data. A separate held-out test can remain untouched only if it is kept outside those inputs; this separation is not currently enforced or evaluated by the code. Add a test-manifest isolation check and a one-time final evaluator before the proposed three-way experiment is considered ready.

The full-run record saves the resolved configuration, seed, Python/PyTorch/torchvision/CUDA/GPU versions, train and validation manifest hashes/counts, metric histories, and validation-selected checkpoint. Gaps remain: no CUDA driver version or complete dependency lock/snapshot is recorded; no source revision identifier is recorded; and deterministic settings do not guarantee every CUDA operation is bitwise deterministic. Save those run identifiers (and clearly state the reproducibility limits) before a full run.

The current configuration defaults to batch size 32 for full training and batch size 2 for the pilot. The prior pilot does not establish memory feasibility for batch 32. The training path does not record peak CUDA memory or provide an automatic out-of-memory batch-size fallback. On a 4 GB RTX 3050, batch 32 is unverified and may exceed available memory. Before full training, add/enable peak allocated/reserved-memory logging, run a bounded batch-size check, and document a manually selected safe batch size plus an explicit restart/fallback procedure. Do not silently retry a partially completed epoch at a different batch size.

The requested pytest invocation was attempted. Its first run could not create pytest temporary directories in the sandbox-managed Windows temporary path. A rerun with `TEMP`/`TMP` redirected to a repository-local temporary directory executed all 25 tests successfully, but pytest returned exit code 1 due a Windows `WinError 183` warning while creating the existing `.pytest_cache` path. Thus the test cases passed, but the requested test command has not yet completed with a clean process exit; repeat with a writable, clean pytest temp/cache location before treating verification as fully clean.

No dataset, manifest, partitions, model code, or pilot artifacts were changed in Task 9. Only this readiness plan was updated to correct stale pilot/weight-cache status and record the implementation gaps above.

## Task 10 completed exploratory run (2026-10-24)

Run command: `.venv-pytorch315\\Scripts\\python.exe scripts\\train_classifier.py experiment --allow-unverified-folder-labels`.

Run artifacts are in `artifacts/runs/experiment-20261024T105610.748882Z/`. The original `reports/image_manifest.csv` SHA-256 remained `0b45e3b60c3f7fbcc9782ddec4b2eb0faa027cb54d7a61d432d1ce88a66bee93`; source images and prior audit outputs were not modified. The saved 80/10/10 split uses exact SHA-256 groups and is recorded as hash-disjoint. Counts are image rows; class 0 is the provisional `Myopia_images` mapping and class 1 is provisional `Normal_images`:

| Partition | Images | Class 0 | Class 1 | Exact-hash groups |
|---|---:|---:|---:|---:|
| Train | 99,835 | 50,635 | 49,200 | 91,040 |
| Validation | 12,480 | 6,330 | 6,150 | 12,480 |
| Held-out test | 12,479 | 6,329 | 6,150 | 12,479 |

The run used batch size 8 throughout, with no OOM fallback. Stage 1 stopped after 5 epochs; fine-tuning stopped after 9 epochs under validation-loss patience. The validation-selected checkpoint is `checkpoints/run-20261024T105716.166601Z/efficientnet_b0_best_validation.pt`, selected at fine-tuning epoch 6 with validation loss 0.0024453. Peak per-epoch PyTorch CUDA allocator usage recorded was 143.7 MiB allocated and 234 MiB reserved. Test-pass peak was 122.6 MiB allocated and 190 MiB reserved.

The one-time test result was accuracy 0.999519, precision 0.999675, recall 0.999350, F1 0.999512, and ROC-AUC 0.999994. The confusion matrix in label order [0, 1] was `[[6327, 2], [4, 6146]]`, with supports 6,329 and 6,150. Per-example predictions and probabilities are saved in `test_predictions.csv`; aggregate metrics are in `test_metrics.json`. These unexpectedly high scores remain strictly exploratory: labels are unverified folder-derived conventions, and exact-hash disjointness does not establish patient independence or rule out near-duplicate/source artifacts. They do not establish clinical performance or reproduce the paper's result.

Verification: the requested suite displayed **28 passed**. On Windows/Python 3.15, the pytest process then exited with native status `-1073741819` (`0xC0000005`, access violation) after the training smoke test; that test passes when isolated assertions are evaluated, but its interpreter exit is not clean. Torch/torchvision imports and the EfficientNet construction test exited cleanly in isolation. The training command also printed completion and wrote all expected artifacts, but its shell reported exit code 1. Treat these as Python/PyTorch Windows process-shutdown anomalies still requiring investigation; do not equate them with a clean process exit.

The successful run closes the earlier code gaps for pairwise exact-hash partition isolation, validation-only checkpoint selection, delayed test evaluation, 8→4→2 OOM fallback, and peak allocator logging. The final test partition was not loaded for image evaluation until both stages and checkpoint selection completed. No test metric informed training or selection.

Remaining before interpreting or extending these results:

- Verify/pin the exact Kaggle revision used locally and retain the card/license evidence.
- Record the unresolved 45-image disagreement without inventing a cause; seek source or author clarification if available.
- Confirm folder-to-class mapping and keep labels explicitly dataset-derived and clinically unverified.
- Investigate and resolve the reproducible Python 3.15/PyTorch native access violation after the test suite's training smoke test, without silently changing Python or dependency versions.
- Obtain clinical label definitions/reference-standard evidence and patient/eye identifiers if clinical or patient-independent claims are intended.
- Consider near-duplicate and source-artifact checks before interpreting the near-perfect test scores.
- Treat this result as an exploratory replication attempt, not exact reproduction or clinical validation.

**Next task:** resolve the Windows/Python 3.15 native shutdown issue, then investigate the source, label validity, and possible near-duplicate or acquisition artifacts before interpreting these exploratory metrics. Patient-independent or clinical validation requires documented reference labels and patient/eye identifiers or a suitable external cohort.
