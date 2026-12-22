"""Download the pinned primary 10-Ks, or verify local copies offline."""

import argparse
import hashlib
import json
import logging
import os
import re
import time
from dataclasses import asdict
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx
from dotenv import load_dotenv

from filing_analyst.config import PROJECT_ROOT
from filing_analyst.logger import configure_logging
from .manifest import Filing, read_manifest

LOG = logging.getLogger(__name__)
RAW = PROJECT_ROOT / "data" / "raw"


def retry_delay(header: str | None, attempt: int) -> float:
    delay = 2 ** attempt
    if header:
        try:
            seconds = int(header) if header.isdigit() else (
                parsedate_to_datetime(header) - datetime.now(UTC)
            ).total_seconds()
            return max(delay, seconds)
        except (TypeError, ValueError, OverflowError):
            pass
    return delay


def primary_html(item: Filing, data: bytes) -> bytes:
    """Remove a trailing delivery script only when it explains the exact excess."""
    excess = len(data) - item.primary_bytes
    if 0 < excess <= 512:
        tail = data[-1024:]
        match = re.search(
            rb'<script type="text/javascript" +src="/[A-Za-z0-9_/-]+"></script>'
            rb'(?=</body>\s*</html>\s*\Z)', tail
        )
        if match and len(match[0]) == excess:
            return data[:-1024] + tail[:match.start()] + tail[match.end():]
    return data


def validate(item: Filing, data: bytes) -> str:
    if len(data) != item.primary_bytes:
        raise ValueError(f"{item.accession}: expected {item.primary_bytes} bytes, got {len(data)}")
    lower = data.lower()
    if not all(marker in lower for marker in (b"<html", b"</html>", b"10-k", b"us-gaap")):
        raise ValueError(f"{item.accession}: invalid 10-K HTML")
    return hashlib.sha256(data).hexdigest()


def atomic_write(path: Path, data: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        tmp = Path(temp.name)
        try:
            temp.write(data)
            temp.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


class Downloader:
    def __init__(self, client: httpx.Client, root: Path = RAW):
        self.client = client
        self.root = root
        self.next_request = 0.0

    def fetch(self, item: Filing) -> bytes:
        agent = os.getenv("SEC_USER_AGENT", "").strip()
        if " " not in agent:
            agent = f"Agentic Filing Analyst {agent}"
        if not re.fullmatch(r"[ -~]+ [^@\s]+@[^@\s]+\.[^@\s]+", agent) or not agent.isascii():
            raise ValueError("Set SEC_USER_AGENT in .env with project name and contact email")
        for attempt in range(3):
            wait = self.next_request - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self.next_request = time.monotonic() + 1
            try:
                response = self.client.get(
                    item.download_url, headers={"User-Agent": agent}, follow_redirects=False
                )
                response.raise_for_status()
            except httpx.HTTPStatusError as error:
                if error.response.status_code not in {429, 500, 502, 503, 504} or attempt == 2:
                    raise
                delay = retry_delay(error.response.headers.get("Retry-After"), attempt)
                if delay > 60:
                    raise
            except (httpx.TimeoutException, httpx.NetworkError):
                if attempt == 2:
                    raise
                delay = retry_delay(None, attempt)
            else:
                if "text/html" not in response.headers.get("content-type", "").lower():
                    raise ValueError("Expected HTML from SEC")
                return response.content
            LOG.warning("Retrying %s in %.1fs", item.accession, delay)
            time.sleep(delay)
        raise RuntimeError("Retry limit reached")

    def acquire(self, item: Filing, offline: bool = False) -> Path:
        path = self.root / item.ticker / item.accession / item.download_url.split("/")[-1]
        sidecar = path.with_suffix(".json")
        if path.exists() and sidecar.exists():
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            digest = validate(item, path.read_bytes())
            if metadata.get("sha256") != digest or metadata.get("filing") != asdict(item):
                raise ValueError(f"Cache mismatch for {path}. Inspect before replacing.")
            LOG.info("Verified %s", path.name)
            return path
        if offline:
            raise ValueError(f"Missing cached document or metadata for {path.name}")
        received = self.fetch(item)
        data = primary_html(item, received)
        digest = validate(item, data)
        record = {
            "filing": asdict(item),
            "received_bytes": len(received),
            "received_sha256": hashlib.sha256(received).hexdigest(),
            "delivery_script_removed": received != data,
            "sha256": digest,
            "downloaded_at": datetime.now(UTC).isoformat(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path, data)
        atomic_write(sidecar, json.dumps(record, indent=2).encode())
        LOG.info("Saved %s (%d bytes) SHA-256 %s", path.name, len(data), digest)
        return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Only verify cached files")
    args = parser.parse_args()
    load_dotenv(PROJECT_ROOT / ".env")
    configure_logging()
    try:
        filings = read_manifest()
        with httpx.Client(timeout=30) as client:
            downloader = Downloader(client)
            for item in filings:
                downloader.acquire(item, offline=args.offline)
        LOG.info("Verified %d filings (%d bytes)", len(filings), sum(i.primary_bytes for i in filings))
    except (ValueError, OSError, httpx.HTTPError) as error:
        LOG.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
