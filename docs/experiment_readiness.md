# Dataset validity and experiment readiness

## Decision

**CONDITIONAL GO for preparing a reproducible binary image-classification experiment that follows the paper's dataset-defined `Myopia` / `Normal` folders. NO-GO for clinical diagnostic claims, progression prediction, or claiming exact reproduction of the paper's 97% result.** The paper identifies the Kaggle *Myopia Image Dataset* as its source, and the user-provided Kaggle data-card screenshot describes the same two classes and counts as the local audit. This establishes a traceable dataset attribution, but not an independently verified clinical labeling protocol. Before any training, the dataset revision and split must be pinned and the count discrepancy and leakage risks acknowledged.

This review and its companion [`replication_plan.md`](replication_plan.md) do not train a model or create partitions.

## Label validity and provenance

### What is supported

The reference paper, Laksono and Winarno, “Myopia Identification by Fundus Photo Image Classification Using Convolutional Neural Network,” *Journal of Applied Informatics and Computing*, 9(5), October 2025, pp. 2801–2806, names the Kaggle source as [Myopia Image Dataset](https://www.kaggle.com/datasets/kellysanderson/myopia-image-dataset). Table II lists `Myopia` and `Normal`; the preprocessing section says folder directories were automatically mapped to binary labels. The data-card screenshot supplied with this task names the same dataset, describes fundus images labeled myopia or normal, shows the same class counts as the local folder counts, and displays an Apache 2.0 license.

The local audit confirms 124,794 readable 224×224 RGB files: 63,294 in `Myopia_images` and 61,500 in `Normal_images`. The local manifest preserves folder-derived labels as provisional. The source attribution is now documented by the paper and card, rather than inferred from folder names alone.

### What remains unverified

The paper and Kaggle data card describe the class labels, but the reviewed material does not provide diagnostic thresholds, linked refraction records, clinician annotator identities, adjudication, or a quality-control protocol for each image. Automatic folder-to-class mapping documents how the software obtained its target; it does not validate the target against a clinical reference standard. Treat these as **dataset-provided, folder-derived labels**, and mark them unverified for clinical truth. Do not report diagnostic utility or clinical validation on this evidence alone.

The paper names the Kaggle dataset as its source, but does not establish that the local directory is byte-for-byte the same Kaggle revision: no downloaded revision/date, file-level source mapping, or author-provided split manifest is in this repository. The screenshot indicates Apache 2.0 for the page it captures; retain the dataset page/version and verify the terms associated with the exact downloaded revision before redistribution or other use. The paper's own article license is not the image dataset license.

## Dataset count discrepancy

The paper states a dataset total of **124,749** in the abstract, section II.B, and Table II. On page 4, it gives **63,294 myopia** and **61,500 normal**, which sum to **124,794**. The local audit and the supplied Kaggle screenshot also show **124,794** total with those same class counts. Thus, the paper's stated total is 45 lower than the sum of its own class counts and the observed local/card total. The materials reviewed do not explain why. This report does not infer a typo, filtering step, or dataset revision as the cause. Preserve both reported numbers in replication records and seek clarification or a source-version reconciliation if possible.

## Exact duplicates and leakage

The local audit uses exact SHA-256 equality and reports 124,794 files, 115,999 distinct hashes, 8,795 duplicate groups containing 17,590 files, and 115,999 files remaining if one copy per hash were retained. Each group has two copies. All 8,795 groups occur within `Myopia_images`; no exact-hash group crosses the observed folders. The myopia folder has 63,294 files and 54,499 unique hashes; the normal folder has 61,500 files and 61,500 unique hashes. Exact copies must remain in the same partition in every future split. Use manifest SHA-256 as the group key and verify partition hash sets are disjoint.

The paper describes manual `train` and `val` folders, but reports no deduplication check or group-aware assignment. With 8,795 exact duplicate groups in the local copy, independent random file assignment could place the same bytes on both sides of an evaluation split and inflate performance. The paper does not say whether this occurred; do not assert that it did.

No patient or eye IDs are present in the local data. Exact-hash grouping cannot identify different images from the same eye/person, separate visits, or re-encoded/cropped near-duplicates. The audit did not perform approximate duplicate detection. Any near-duplicate analysis must be separate, explicitly approximate, and reviewed as candidates. No patient-level independence can be claimed.

## Research scope

The target is the paper's **fundus-image binary classification** setup, not longitudinal progression prediction. This classification task assigns each image to the dataset-provided `Myopia` or `Normal` folder class. It does not predict change in spherical equivalent (SE), axial length (AL), or treatment response. Progression and intervention questions would require linked patients and eyes, dated repeated SE/AL outcomes, a defined prediction horizon, and intervention assignment, timing, adherence, and outcomes. Those data were not found in the audit.

## Readiness and training gate

The repository now has the implementation foundation: lazy manifest-backed loading, configurable transforms, an ImageNet-weighted EfficientNetB0 binary head, two-stage training, early stopping/checkpointing, metrics, reproducibility records, and exact-hash guards for pilot selection and supplied train/validation manifests. The environment remains Python 3.15 `.venv-pytorch315`. A CUDA pilot entry point exists, but was not run as part of this task. The official ImageNet weights were not in the local torchvision cache; fetching is available only with the explicit `--allow-weight-download` flag. The following must be decided and recorded before a full training run:

1. Pin the Kaggle dataset revision/download date and preserve the applicable data-card/license evidence; reconcile the paper's 45-image total discrepancy where source files permit.
2. Treat targets as dataset-provided folder labels, not independently verified clinical diagnoses. Confirm directory-to-class mapping (`myopia = 0`, `normal = 1`, as page 6 states) explicitly in the experiment config and logs.
3. Adopt and document a group-aware split before training; keep exact SHA-256 groups indivisible. Keep patient-level independence explicitly unknown without identifiers.
4. Review the explicit defaults chosen for details omitted by the paper (listed in the replication plan), and approve the split manifests before fitting; save seeds, package versions, code revision, split manifests, configs, and checkpoints. The CLI does not create partitions.

The classifier adapter requires the explicit `--allow-unverified-folder-labels` flag, and recorded runs label their targets as unverified folder-derived classes. The pilot is one optimizer step plus one validation pass over tiny, deterministic, exact-hash-disjoint samples; it is not a performance evaluation. The default pilot batch size is 2. No full training or pilot was performed for this implementation task.

Until these are recorded, the decision is **conditional**, and the full training schedule should not be started. If these conditions are met, an exploratory replication of the paper's binary classification method can proceed without making clinical validation claims. Evaluating on a held-out set not used for early stopping is methodologically preferable, but would be a documented protocol improvement/deviation from the paper's described reuse of its `val` set.

## Reported result versus independent validation

The paper reports 97% accuracy. Page 7's classification report shows accuracy 0.97 over 24,960 examples, Normal precision/recall/F1 of 0.96/0.99/0.97 (support 12,660), and Myopia values 0.99/0.96/0.97 (support 12,300). Its confusion matrix, with rows as true labels and columns as predicted labels, is:

| True \ Predicted | Normal | Myopia |
|---|---:|---:|
| Normal | 12,491 | 169 |
| Myopia | 474 | 11,826 |

The methods prose names AUC as an evaluation metric, but the reviewed results page provides no numeric AUC value. These are the paper's reported results, not results verified by this repository. A new run cannot independently validate those figures unless the data revision, evaluation set, preprocessing, model, and training protocol are sufficiently matched and the split is known. Since the paper does not document exact file assignments or a seed and appears to use its validation data for early stopping and final evaluation, exact reproduction and an independent unbiased test are separate goals. Do not claim the paper was reproduced solely because the same architecture and headline accuracy are obtained.

## Evidence reviewed

- Uploaded reference paper, *Myopia Identification by Fundus Photo Image Classification Using Convolutional Neural Network*, pp. 1, 4–7; dataset URL, method, split descriptions and results are captured in [`replication_plan.md`](replication_plan.md).
- User-provided Kaggle data-card screenshot; the card title, class descriptions, counts, and displayed Apache 2.0 license match the local directory. The screenshot is evidence of the displayed card, not proof of the revision of the local download.
- [`reports/dataset_audit.md`](../reports/dataset_audit.md), [`reports/dataset_provenance.md`](../reports/dataset_provenance.md), [`reports/duplicate_analysis.md`](../reports/duplicate_analysis.md), and [`reports/image_manifest.csv`](../reports/image_manifest.csv).
- [`docs/data_pipeline_readiness.md`](data_pipeline_readiness.md), [`docs/research_scope.md`](research_scope.md), README, JSON configs, pipeline implementation, and tests.

No images, manifest, audit report, or partition were changed or created for this review.
