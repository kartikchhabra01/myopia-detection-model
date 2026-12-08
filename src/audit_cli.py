"""Command-line entry point."""
import argparse, logging
from pathlib import Path
from .audit.runner import run_audit
from .config import load_config
from .utils.logging_config import configure_logging

def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only myopia dataset audit")
    parser.add_argument("--config", type=Path, default=Path("configs/data.json"))
    parser.add_argument("--dataset", type=Path, help="Override dataset_root in the JSON config")
    args = parser.parse_args(); configure_logging()
    if not args.config.is_file():
        parser.error(f"Config not found: {args.config}")
    try:
        config = load_config(args.config)
    except (OSError, ValueError) as exc:
        parser.error(f"Unable to load config {args.config}: {exc}")
    root = args.dataset or Path(config["dataset_root"])
    if not root.is_absolute(): root = (args.config.parent.parent / root).resolve()
    reports = Path(config.get("reports_dir", "reports")); reports = reports if reports.is_absolute() else args.config.parent.parent / reports
    report = run_audit(root, reports, {e.lower() for e in config.get("image_extensions", [])}, {e.lower() for e in config.get("metadata_extensions", [])}, bool(config.get("hash_duplicates", True)), int(config.get("progress_every", 1000)))
    logging.info("Audit complete: %s images; reports saved under %s", report["images"]["images_checked"], reports.resolve())

if __name__ == "__main__": main()
