"""Read and validate the pinned SEC primary-document inventory."""

import csv
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from filing_analyst.config import MANIFEST_PATH


@dataclass(frozen=True)
class Filing:
    ticker: str
    cik: str
    period_end: str
    form: str
    accession: str
    primary_bytes: int
    download_url: str
    index_url: str


def read_manifest(path: Path = MANIFEST_PATH) -> list[Filing]:
    filings = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        for line, row in enumerate(csv.DictReader(source), start=2):
            try:
                item = Filing(**(row | {"primary_bytes": int(row["primary_bytes"])}))
                period = date.fromisoformat(item.period_end)
                if not (
                    re.fullmatch(r"[A-Z]{1,8}", item.ticker)
                    and re.fullmatch(r"\d{10}", item.cik)
                    and re.fullmatch(r"\d{10}-\d{2}-\d{6}", item.accession)
                    and item.form == "10-K"
                    and item.primary_bytes > 0
                    and item.accession not in seen
                ):
                    raise ValueError("Invalid or duplicate filing")
                base = (
                    f"https://www.sec.gov/Archives/edgar/data/{int(item.cik)}/"
                    f"{item.accession.replace('-', '')}/"
                )
                # This snapshot uses ticker-date filenames for both issuers.
                if (item.download_url != f"{base}{item.ticker.lower()}-{period:%Y%m%d}.htm"
                        or item.index_url != f"{base}{item.accession}-index.htm"):
                    raise ValueError("Unexpected SEC URL")
            except (TypeError, ValueError, KeyError) as error:
                raise ValueError(f"Invalid manifest line {line}: {error}") from error
            seen.add(item.accession)
            filings.append(item)
    if not filings:
        raise ValueError("Empty manifest")
    return filings


def resolve(ticker: str, year: int) -> Filing:
    """Select a single fiscal period before either retrieval strategy runs."""
    matches = [f for f in read_manifest()
               if f.ticker == ticker.upper() and f.period_end[:4] == str(year)]
    if len(matches) != 1:
        raise ValueError("Select one available ticker and fiscal year in data/filings.csv")
    return matches[0]
