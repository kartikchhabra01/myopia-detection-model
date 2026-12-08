"""Privacy-conscious metadata discovery and schema summaries."""
import json
from pathlib import Path
from typing import Any
import pandas as pd

FIELDS = {"patient_id": ["patient", "subject", "participant", "person", "case_id"],
          "examination_date": ["date", "visit", "exam", "timepoint"],
          "age": ["age"], "spherical_equivalent": ["spherical_equivalent", "spherical equivalent", "se", "sphere"],
          "axial_length": ["axial_length", "axial length", "al"],
          "intervention": ["intervention", "treatment", "therapy", "atropine", "control"]}
PATH_HINTS = ("image", "path", "file", "filename", "label", "class", "diagnos")

def _read(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        return pd.read_csv(path, sep="\t" if suffix == ".tsv" else ",", nrows=None)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".json":
        return pd.read_json(path, lines=True) if path.read_text(encoding="utf-8-sig").lstrip().startswith("{") else pd.read_json(path)
    if suffix == ".xml":
        return pd.read_xml(path)
    raise ValueError(f"Unsupported metadata format: {suffix}")

def audit_metadata(paths: list[Path]) -> dict[str, Any]:
    """Report metadata schemas and missingness, never cell values or identifiers."""
    files: list[dict[str, Any]] = []; available = {key: False for key in FIELDS}
    for index, path in enumerate(paths, 1):
        safe_name = f"metadata_file_{index:03d}{path.suffix.lower()}"
        try:
            frame = _read(path)
            names = [str(c) for c in frame.columns]
            normalized = [c.strip().lower().replace("-", "_") for c in names]
            for key, hints in FIELDS.items():
                available[key] |= any(any(h == col or h in col for h in hints) for col in normalized)
            files.append({"file": safe_name, "rows": int(len(frame)), "columns": names,
                          "dtypes": {str(c): str(t) for c, t in frame.dtypes.items()},
                          "missing_counts": {str(c): int(n) for c, n in frame.isna().sum().items()},
                          "potential_image_or_label_columns": [names[i] for i, c in enumerate(normalized) if any(h in c for h in PATH_HINTS)]})
        except Exception as exc:
            files.append({"file": safe_name, "error": type(exc).__name__})
    return {"metadata_file_count": len(paths), "files": files, "field_availability": available,
            "patient_level_leakage_risk": "Repeated-patient leakage cannot be assessed unless patient identifiers and visit linkage are present and validated."}
