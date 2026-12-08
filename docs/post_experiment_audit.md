# Post-experiment audit: saved EfficientNetB0 run

**Scope.** This review inspected `artifacts/runs/experiment-20261024T105610.748882Z/` and the existing image manifest and images. It did not retrain, change any image, overwrite the run, or change the saved predictions. Folder-derived targets remain unverified; patient IDs are unavailable, so patient-level independence is unknown.

## 1. Prediction and metric consistency

The saved `test_predictions.csv` contains 12,479 rows and these columns: relative path, exact SHA-256, target, class-1 probability, predicted class, and target-status marker. Every path/hash pair matches `partitions/test.csv`; every target matches the configured folder mapping (Myopia=0, Normal=1); all rows mark the target as `unverified_dataset_folder_label`; and all predicted classes match the saved class-1 probability threshold of 0.5.

Metrics were recomputed independently from the row-level CSV. The resulting accuracy, precision, recall, F1, ROC-AUC, confusion matrix, and class supports match `test_metrics.json` (floating-point values within 1e-12):

| Metric | Recomputed value |
|---|---:|
| Accuracy | 0.9995191922 |
| Precision, positive class 1 | 0.9996746910 |
| Recall, positive class 1 | 0.9993495935 |
| F1, positive class 1 | 0.9995121158 |
| ROC-AUC | 0.9999938854 |
| Confusion matrix, rows=true and columns=predicted, labels [0,1] | `[[6327, 2], [4, 6146]]` |
| Support, class 0 / class 1 | 6,329 / 6,150 |

All six misclassifications have the following saved probabilities. `p(class 1)` is the saved `probability_class_1`; confidence is the probability assigned to the predicted class.

| Relative path | Target → prediction | p(class 1) | Predicted-class confidence |
|---|---:|---:|---:|
| `Myopia_images/myopia37566.jpg` | 0 → 1 | 0.5594534 | 0.5594534 |
| `Myopia_images/myopia56999.png` | 0 → 1 | 0.7075708 | 0.7075708 |
| `Normal_images/normal52238.jpg` | 1 → 0 | 0.2059479 | 0.7940521 |
| `Normal_images/normal52839.jpg` | 1 → 0 | 0.2124967 | 0.7875033 |
| `Normal_images/normal56305.jpg` | 1 → 0 | 0.4873968 | 0.5126032 |
| `Normal_images/normal56988.jpg` | 1 → 0 | 0.0000039565 | 0.9999960 |

The confidence distribution is highly saturated: 12,408/12,479 predictions (99.43%) have predicted-class confidence at least 0.99; the median, 90th percentile, and 99th percentile are all 1.0 at the saved precision. One of six errors is also at confidence about 0.999996. This is a calibration and robustness warning, not evidence that the metrics are incorrect. No calibration analysis or clinical label validation is available.

The six images were visually reviewed without editing them. They show variation in illumination, focus, optic-disc position, framing, and visible field-of-view borders. `normal56305.jpg` is especially low-detail with a visibly cropped/bordered field. These are image observations only; they do not validate or invalidate the assigned classes.

## 2. Split and exact-hash verification

The saved split configuration's SHA-256 values match the current bytes of the source image manifest and each saved partition CSV. Independently read partition SHA-256 sets are pairwise disjoint:

| Partition | Rows | Unique hashes | Manifest SHA-256 |
|---|---:|---:|---|
| Train | 99,835 | 91,040 | `0eafc179bbdd20a7fe99222b522cd4940771db1295b3acd97b07615e256916c0` |
| Validation | 12,480 | 12,480 | `254b1e390d3d1c2abcab705ab7ec8b680cbeeb2fc04804052de24abbcc756127` |
| Test | 12,479 | 12,479 | `e4212236102e77f0655a57520ca3493da87f081f7920fdaa4bfc1e36b1bc71ad` |

SHA-256 intersections were zero for train/validation, train/test, and validation/test. The three partition CSV digests match `split_config.json`. Test prediction paths and hashes also match the test manifest. No exact-hash group crosses partitions.

The duplicate analysis previously found 8,795 two-copy groups. The saved partition counts place the duplicate multiplicity in train: train has 8,795 more rows than unique hashes, while validation and test have one row per hash. Thus the split keeps exact copies together, but duplicate-bearing groups were not distributed proportionally across partitions. This makes training contain repeated Myopia examples while the validation/test sets contain no exact repeats. It does not constitute exact-hash leakage, but it changes the effective weighting of training examples and should be recorded when interpreting the experiment.

## 3. Approximate near-duplicate and acquisition-artifact review

Exact SHA-256 is definitive for byte-identical files, not re-encoded, resized, recolored, or slightly cropped copies. A first global 64-bit difference-hash band index produced about 87.4 million cross-partition candidates because the low-resolution fundus hashes share many bands. That broad candidate set was stopped before materializing or treating it as a duplicate list. A bounded follow-up compared each of the six errors against one representative for each of the 115,999 unique exact hashes, using grayscale resize to 9×8 pixels and a 64-bit horizontal difference hash. This is an approximate screening method, not a validated duplicate classifier.

Notable findings:

- `Normal_images/normal52237.jpg` and `Normal_images/normal52238.jpg` are both in the held-out test partition, have different SHA-256 values and no exact-duplicate group ID, but have a 64-bit difference-hash distance of 4 and aligned grayscale pixel correlation about 0.904 (mean absolute pixel difference 7.44/255). Visual review shows very similar retinal structure. This is a strong near-duplicate/same-acquisition candidate for manual provenance review. Both remain in the same test partition, so this pair is not cross-partition leakage; it may reduce the effective number of independent test images if confirmed. `normal52237.jpg` was classified as class 1 with p(class 1)=0.949673; `normal52238.jpg` was one of the six errors.
- `Myopia_images/myopia37566.jpg` (test) and `Normal_images/normal54809.jpg` (train) have difference-hash distance 2; their aligned grayscale pixel correlation is 0.845 and mean absolute difference 20.24/255. Visual inspection does not establish that they are the same acquisition. Treat this as a coarse cross-class cross-partition similarity candidate, not a duplicate finding.
- `Normal_images/normal52238.jpg` (test) and `Myopia_images/myopia26628.jpg` (train) have difference-hash distance 3, grayscale correlation 0.823, and mean absolute difference 27.43/255. This is also an approximate candidate only; the reviewed images do not establish identity.
- The nearest difference-hash distances for the other four errors were 5 (`myopia56999.png`), 6 (`normal52839.jpg`), 8 (`normal56305.jpg`), and 8 (`normal56988.jpg`). The search threshold of 3 found no similarly close candidates for those four.

The format mix also differs by folder in the full manifest: Myopia has 11,639 JPEG/JPG files out of 63,294 (18.389%), while Normal has 5,109 out of 61,500 (8.307%). All images are listed as 224×224 RGB, but encoding format and folder may still carry acquisition/source cues. The saved row counts show format composition also varies across partitions. This is a potential source/acquisition confound to investigate; it is not proof that the network used that cue. Filename stems are folder-specific, and no patient identifiers or capture provenance are present. Therefore neither filename sequence nor visual similarity can establish identity or patient independence.

The saved split manifests show the following format composition (JPEG means `.jpg` or `.jpeg`):

| Partition | Folder | JPEG/JPG | PNG |
|---|---|---:|---:|
| All images | Myopia | 11,639 | 51,655 |
| All images | Normal | 5,109 | 56,391 |
| Train | Myopia | 10,831 | 39,804 |
| Train | Normal | 4,127 | 45,073 |
| Validation | Myopia | 400 | 5,930 |
| Validation | Normal | 503 | 5,647 |
| Test | Myopia | 408 | 5,921 |
| Test | Normal | 479 | 5,671 |

For example, JPEG/JPG comprises 21.4% of training Myopia rows but about 6.3–6.5% of validation/test Myopia rows. This split shift arises alongside the training-only repeated exact-hash groups and is another reason not to assume the test score reflects generalization to a new acquisition source. It should be checked before any follow-up experiment.

## 4. Python 3.15 shutdown investigation

Environment recorded in the run: Python 3.15.0, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, CUDA runtime 13.0, NVIDIA RTX 3050 Laptop GPU. Minimal commands were run in separate Python processes and their PowerShell `$LASTEXITCODE` values were captured:

| Probe | Result |
|---|---|
| `.venv-pytorch315\Scripts\python.exe -c "print('plain interpreter completed')"` | Exit 0 |
| `.venv-pytorch315\Scripts\python.exe -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"` | Printed `2.14.1+cu130 0.29.1+cu130 True`; exit 0 |
| CPU `Linear` forward without backward | Exit 0 |
| Construct `torch.optim.Adam` without stepping | Exit 0 |
| CUDA tensor creation plus `torch.cuda.synchronize()` | Printed completion; exit 0 |
| CPU forward, loss, `backward()`, and Adam `step()` | Printed every stage including optimizer-step completion, then faulthandler reported `Windows fatal exception: access violation`; exit `-1073741819` (`0xC0000005`) |
| CPU backward without an optimizer | Printed `backward completed`, then the same fatal shutdown exception; exit `-1073741819` |
| CUDA `Linear` forward, `backward()`, and `torch.cuda.synchronize()` | Printed `CUDA backward completed` (with a cuBLAS primary-context warning), then the same fatal shutdown exception; exit `-1073741819` |

The minimal CPU autograd reproduction command was:

```powershell
.venv-pytorch315\Scripts\python.exe -X faulthandler -c "import torch; m=torch.nn.Linear(3,1); y=m(torch.rand(1,3)).sum(); y.backward(); print('backward completed',flush=True)"
```

It printed `backward completed`, then faulthandler reported the access violation; its captured exit code was `-1073741819`. A staged forward/loss/backward/Adam command likewise printed through `optimizer step` before the same shutdown fault. The CUDA probe was:

```powershell
.venv-pytorch315\Scripts\python.exe -c "import torch; x=torch.ones(1,device='cuda'); torch.cuda.synchronize(); print('CUDA tensor completed',x.item())"
```

It printed `CUDA tensor completed 1.0` and exited 0.

The CUDA autograd probe used no dataset or training schedule:

```powershell
.venv-pytorch315\Scripts\python.exe -X faulthandler -c "import torch; m=torch.nn.Linear(3,1,device='cuda'); x=torch.rand(1,3,device='cuda'); loss=m(x).sum(); loss.backward(); torch.cuda.synchronize(); print('CUDA backward completed',flush=True)"
```

It warned that cuBLAS had to initialize the primary CUDA context, completed the backward pass and synchronization, printed `CUDA backward completed`, then failed at shutdown with the same native exit status.

The full requested test command was run with pytest's temporary directory redirected into a writable repository-local temp folder and cache provider disabled:

```powershell
New-Item -ItemType Directory -Force -Path .pytest-tmp | Out-Null
$env:TEMP=(Resolve-Path .pytest-tmp).Path
$env:TMP=$env:TEMP
$env:PYTHONFAULTHANDLER='1'
.venv-pytorch315\Scripts\python.exe -X faulthandler -m pytest -v -p no:cacheprovider
$pytestCode=$LASTEXITCODE
Write-Output "PYTEST_ACTUAL_EXIT=$pytestCode"
```

Pytest reported **28 passed in 7.19s**, then emitted a Windows fatal access violation with no Python frame or C stack; captured actual process exit was `-1073741819` (`0xC0000005`). The isolated `test_metrics_and_one_batch_train_validation` also displayed a pass but ended with the same status. Plain interpreter startup, imports, forward-only CPU use, and a CUDA tensor allocation/synchronization exited cleanly. The smallest reproducer found so far is CPU autograd backward followed by interpreter finalization; a separate CUDA autograd backward and synchronization probe also completed before the same shutdown fault. Evidence therefore places the failure after autograd has completed, during native shutdown, on both tested devices. It does not occur on import or simple CUDA tensor use. The precise faulty component (PyTorch build, Python 3.15 ABI/runtime interaction, or another native dependency) is not established, and no dependency or Python version was changed.

The previous full experiment process printed its completion message and produced all expected metrics/checkpoint artifacts, but its shell returned exit code 1. That is consistent with a shutdown issue, but the exact full-run process exit was not re-run under faulthandler because retraining was prohibited. Do not state that the CUDA training run itself raised this access violation without that direct trace.

## Commands and limitations

Commands used for independent consistency/hash checks and the targeted perceptual screen were inline, read-only Python 3.15 invocations against the saved CSVs and existing images. The approximate dHash screen did not generate a comprehensive all-dataset near-duplicate catalogue. It found candidates for targeted review only. No images, manifests, predictions, checkpoints, or prior audit reports were modified. The only deliverable from this audit is this report.

**Interpretation limit:** saved test metrics are mathematically consistent with the saved predictions, but their extreme confidence and accuracy do not establish clinical performance. Exact-hash isolation is verified; patient-level independence, near-duplicate independence, source provenance, and clinical label validity remain unverified.
