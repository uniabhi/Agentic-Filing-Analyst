import csv
import logging
import socket
from unittest.mock import patch

import pytest

from filing_analyst.config import MANIFEST_PATH, log_level
from filing_analyst.llm.settings import Settings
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


def test_test_session_has_no_provider_config_or_external_connections():
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        Settings.from_env()
    with pytest.raises(AssertionError, match="External networking"):
        socket.getaddrinfo("example.invalid", 443)
    with socket.socket() as sock, pytest.raises(AssertionError, match="External networking"):
        sock.connect_ex(("192.0.2.1", 443))


def test_logging_uses_environment(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", " debug ")
    with patch.object(logging, "basicConfig") as setup:
        configure_logging()
    assert setup.call_args.kwargs["level"] == "DEBUG"
