from dataclasses import replace
from unittest.mock import Mock

import httpx
import pytest

from filing_analyst.config import MANIFEST_PATH
from filing_analyst.ingestion import download
from filing_analyst.ingestion.manifest import read_manifest

HTML = b"<html><body>10-K us-gaap</body></html>"
ITEM = replace(read_manifest()[0], primary_bytes=len(HTML))
AGENT = "Example Research test@example.org"


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", AGENT)
    sleep = Mock()
    monkeypatch.setattr(download.time, "sleep", sleep)
    handler = Mock(return_value=httpx.Response(200, content=HTML, headers={"Content-Type": "text/html"}))
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        yield download.Downloader(client, tmp_path), handler, sleep


def test_email_only_agent(setup, monkeypatch):
    downloader, handler, _ = setup
    monkeypatch.setenv("SEC_USER_AGENT", "test@example.org")
    downloader.fetch(ITEM)
    assert handler.call_args.args[0].headers["user-agent"] == "Agentic Filing Analyst test@example.org"


def test_delivery_script_only_when_exact_excess():
    script = b'<script type="text/javascript"  src="/example/abc"></script>'
    received = HTML.replace(b"</body>", script + b"</body>")
    assert download.primary_html(ITEM, received) == HTML
    assert download.primary_html(ITEM, received + b" ") == received + b" "
    assert download.primary_html(ITEM, HTML) == HTML


def test_manifest(tmp_path):
    records = read_manifest()
    assert sum(row.primary_bytes for row in records) == 21_888_411
    assert records[0].cik == "0000789019"
    path = tmp_path / "bad.csv"
    path.write_text(MANIFEST_PATH.read_text().replace("www.sec.gov", "example.org"))
    with pytest.raises(ValueError, match="URL"):
        read_manifest(path)


def test_download_cache_and_tampering(setup, monkeypatch):
    downloader, handler, _ = setup
    path = downloader.acquire(ITEM)
    assert handler.call_args.args[0].headers["user-agent"] == AGENT
    assert path.read_bytes() == HTML
    monkeypatch.delenv("SEC_USER_AGENT")
    assert downloader.acquire(ITEM, offline=True) == path
    assert downloader.acquire(ITEM) == path
    path.write_bytes(HTML.replace(b"body", b"BODY"))
    with pytest.raises(ValueError, match="Cache mismatch"):
        downloader.acquire(ITEM)
    assert handler.call_count == 1


def test_no_contact_or_offline_never_sends(setup, monkeypatch):
    downloader, handler, _ = setup
    with pytest.raises(ValueError, match="Missing"):
        downloader.acquire(ITEM, offline=True)
    monkeypatch.delenv("SEC_USER_AGENT")
    with pytest.raises(ValueError, match="SEC_USER_AGENT"):
        downloader.acquire(ITEM)
    handler.assert_not_called()


@pytest.mark.parametrize("status,attempts", [(403, 1), (302, 1), (503, 3)])
def test_http_failure_limits(setup, status, attempts):
    downloader, handler, _ = setup
    handler.side_effect = lambda request: httpx.Response(status)
    with pytest.raises(httpx.HTTPStatusError):
        downloader.acquire(ITEM)
    assert handler.call_count == attempts


def test_retry_after_and_timeout(setup):
    downloader, handler, sleep = setup
    handler.side_effect = [
        httpx.Response(429, headers={"Retry-After": "5"}),
        httpx.ReadTimeout("timeout"),
        handler.return_value,
    ]
    downloader.acquire(ITEM)
    sleep.assert_any_call(5)
    sleep.assert_any_call(2)
    assert handler.call_count == 3


def test_spacing(setup, monkeypatch):
    downloader, _, sleep = setup
    monkeypatch.setattr(download.time, "monotonic", lambda: 100)
    downloader.fetch(ITEM)
    downloader.fetch(ITEM)
    sleep.assert_called_once_with(1)


@pytest.mark.parametrize("content,mime", [
    (HTML[:-1], "text/html"),
    (b"x" * len(HTML), "text/html"),
    (HTML, "text/plain"),
])
def test_invalid_data_not_saved(setup, content, mime):
    downloader, handler, _ = setup
    handler.return_value = httpx.Response(200, content=content, headers={"Content-Type": mime})
    with pytest.raises(ValueError):
        downloader.acquire(ITEM)
    assert not list(downloader.root.rglob("*.htm"))
