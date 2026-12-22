import csv
import logging
from unittest.mock import patch

from filing_analyst.config import MANIFEST_PATH, log_level
from filing_analyst.logger import configure_logging


def test_manifest_is_available_outside_project_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with MANIFEST_PATH.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {(row["ticker"], row["period_end"]) for row in rows} >= {
        ("MSFT", "2025-06-30"),
        ("MSFT", "2026-06-30"),
        ("GOOG", "2024-12-31"),
        ("GOOG", "2025-12-31"),
    }


def test_default_log_level(monkeypatch):
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    assert log_level() == "INFO"


def test_logging_uses_environment(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", " debug ")
    with patch.object(logging, "basicConfig") as setup:
        configure_logging()
    assert setup.call_args.kwargs["level"] == "DEBUG"
