"""Run from repository root: python scripts/run_audit.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.audit_cli import main

if __name__ == "__main__": main()
