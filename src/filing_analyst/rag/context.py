"""Validate retrieved offsets and combine overlapping windows in relevance order."""

import hashlib
import json
from dataclasses import dataclass

from filing_analyst.ingestion.parse import OUTPUT, VERSION
from filing_analyst.guardrails.policy import check_evidence_text


@dataclass(frozen=True)
class Evidence:
    citation_id: str
    text: str
    start: int
    url: str
    score: float


def read_source(item):
    path = OUTPUT / item.ticker / f"{item.accession}.json"
    source = json.loads(path.read_bytes())
    if any(source["filing"][key] != getattr(item, key)
           for key in ("ticker", "period_end", "accession", "download_url")):
        raise ValueError("Parsed document does not match requested filing")
    if source["section_url"].split("#")[0] != item.download_url:
        raise ValueError("Invalid section link")
    # Validate the parser's citation contract before an ID can reach any tool.
    prefix = f"{item.accession}:{VERSION}:1A"
    if source.get("parser_version") != VERSION or source["tree"].get("id") != prefix:
        raise ValueError("Unexpected filing tree or parser version")
    offset = 0
    for ordinal, row in enumerate(source["passages"], 1):
        text = row["text"]
        check_evidence_text(text)
        end = offset + len(text)
        if (row.get("id") != f"{prefix}:{ordinal:04d}"
                or row.get("start") != offset or row.get("end") != end
                or row.get("sha256") != hashlib.sha256(text.encode()).hexdigest()):
            raise ValueError("Invalid passage identity, offsets or text digest")
        offset = end + 1
    for topic in source["tree"]["topics"]:
        check_evidence_text(topic["title"])
        for risk in topic["risks"]:
            check_evidence_text(risk["title"])
    return source


def aggregate(hits, source):
    rows = {p["id"]: p for p in source["passages"]}
    groups = {}
    for score, doc in hits:
        meta = doc.metadata
        cid = meta["citation_id"]
        row = rows.get(cid)
        if row is None or meta["accession"] != source["filing"]["accession"]:
            raise ValueError("Evidence outside the selected filing")
        start, end = meta["start"], meta["end"]
        if not row["start"] <= start < end <= row["end"]:
            raise ValueError("Invalid source offsets")
        text = row["text"][start - row["start"]:end - row["start"]]
        if text != doc.page_content:
            raise ValueError("Index text differs from the filing")
        groups.setdefault(cid, []).append((start, end, score))

    evidence = []
    for cid, windows in groups.items():
        merged = []
        for start, end, score in sorted(windows):
            if merged and start <= merged[-1][1]:
                left, right, best = merged.pop()
                start, end, score = left, max(end, right), max(score, best)
            merged.append((start, end, score))
        row = rows[cid]
        for start, end, score in merged:
            text = row["text"][start - row["start"]:end - row["start"]]
            evidence.append(Evidence(cid, text, start, source["section_url"], score))
    return sorted(evidence, key=lambda e: e.score, reverse=True)
