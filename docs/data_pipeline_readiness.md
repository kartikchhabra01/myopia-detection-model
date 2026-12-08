# Manifest-backed data pipeline

## Current data and interpretation

- The source is `archive/IMAGES`; the existing `reports/image_manifest.csv`
  contains 124,794 relative image records.
- The audit found 8,795 exact SHA-256 duplicate groups. The existing report
  says all occur within one observed folder and none cross the two folders.
- `Myopia_images` and `Normal_images` are folder names only. The dataset
  exposes them, when explicitly requested, as
  `folder_label_provisional_unverified`; it never returns a generic `label` or
  `target` field. No clinical label definition or patient identifiers are
  available.
- Hash grouping prevents exact-copy leakage only. It does not demonstrate
  patient, eye, or visit independence.
- No train/validation/test assignments are made by this pipeline.

## Implementation

`ManifestImageDataset` in `src/data/dataset.py` reads and validates the CSV
metadata at initialization while decoding image pixels only when an item is
requested. It checks required columns, row structure, relative paths and
containment under the configured root, existence, extension, dimensions,
manifest file size, SHA-256 syntax, and folder/path consistency. Images are
opened and fully decoded on demand, converted to RGB, transformed to tensors,
and checked against their manifest SHA-256 the first time each item is loaded.
Unreadable or changed images raise a path-specific `ImageLoadError`.

`configs/pipeline.json` controls output size, optional horizontal flip,
optional channel normalization, batch size, workers, first-load hash
verification, and whether the explicitly provisional folder name is returned.
The defaults resize to 224x224, do not augment or normalize, verify hashes,
and keep the provisional folder field out of returned samples. Every sample
still states its label status as `unverified_folder_name` or `no_label`.

`group_indices_by_hash()` returns indivisible groups based on the manifest's
exact hashes, including singleton groups. Before any future partition is
used, `assert_no_duplicate_hash_leakage()` can reject hash groups assigned to
more than one partition. This is a validator, not a splitter. Patient-level
independence still cannot be claimed without validated identifiers.

## Verification

Run the full suite from the repository root:

```cmd
.venv-pytorch315\Scripts\python.exe -m pytest -v
```

Run a real-data smoke check that validates manifest paths and loads one batch,
without creating partitions or training a model:

```cmd
.venv-pytorch315\Scripts\python.exe scripts\smoke_data_pipeline.py
```

The smoke check reads only one batch of image pixels; it does not regenerate
the audit reports or modify source images.
