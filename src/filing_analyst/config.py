"""Project paths for the editable UV checkout."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data" / "filings.csv"


def log_level() -> str:
    return os.getenv("LOG_LEVEL", "INFO").strip().upper()
