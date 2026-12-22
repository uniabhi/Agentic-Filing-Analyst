"""Build versioned, citation-ready Item 1A documents from verified local HTML."""

import hashlib
import json
import logging
from dataclasses import asdict
from pathlib import Path

import httpx

from filing_analyst.config import PROJECT_ROOT
from filing_analyst.logger import configure_logging
from .download import Downloader, atomic_write
from .manifest import Filing, read_manifest
from .sections import extract_section

VERSION = "v1"
OUTPUT = PROJECT_ROOT / "data" / "parsed" / VERSION
LOG = logging.getLogger(__name__)


def parse_filing(item: Filing, data: bytes) -> dict:
    anchor, blocks = extract_section(data, item.ticker)
    prefix = f"{item.accession}:{VERSION}:1A"
    section_url = item.download_url + (f"#{anchor}" if anchor else "")
    tree = {"id": prefix, "title": "Item 1A. Risk Factors", "intro_ids": [], "topics": []}
    topic = risk = None
    passages = []
    offset = 0
    for ordinal, block in enumerate(blocks, 1):
        uid = f"{prefix}:{ordinal:04d}"
        if block.kind == "topic":
            topic = {"id": uid, "title": block.text, "intro_ids": [], "risks": []}
            tree["topics"].append(topic)
            risk = None
        elif block.kind == "risk":
            if topic is None:
                raise ValueError("Risk heading without a topic")
            risk = {"id": uid, "title": block.text, "passage_ids": []}
            topic["risks"].append(risk)
        elif risk is not None:
            risk["passage_ids"].append(uid)
        elif block.kind == "subheading":
            raise ValueError("Subheading without a risk")
        else:
            (topic or tree)["intro_ids"].append(uid)

        path = [item.ticker, item.period_end, tree["title"]]
        if topic:
            path.append(topic["title"])
        if risk:
            path.append(risk["title"])
        passages.append({
            "id": uid, "kind": block.kind, "text": block.text, "section_path": path,
            "start": offset, "end": offset + len(block.text),
            "sha256": hashlib.sha256(block.text.encode()).hexdigest(),
        })
        # Offsets refer to the ordered passage texts joined with one newline.
        offset += len(block.text) + 1

    if not tree["topics"] or any(not t["risks"] for t in tree["topics"]):
        raise ValueError("Item 1A has missing topics or risks")
    body_ids = {p["id"] for p in passages if p["kind"] == "paragraph"}
    for t in tree["topics"]:
        for r in t["risks"]:
            if body_ids.isdisjoint(r["passage_ids"]):
                raise ValueError(f"Missing explanation for {r['id']}")
    return {
        "filing": asdict(item), "parser_version": VERSION,
        "source_sha256": hashlib.sha256(data).hexdigest(),
        "section_url": section_url, "tree": tree, "passages": passages,
    }


def save_document(doc: dict, root: Path = OUTPUT) -> Path:
    filing = doc["filing"]
    path = root / filing["ticker"] / f"{filing['accession']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, json.dumps(doc, indent=2, ensure_ascii=False).encode())
    return path


def save_review(documents: list[dict], root: Path = OUTPUT) -> Path:
    """Write a local, human-readable index for checking risk boundaries."""
    lines = ["# Item 1A review", "", "Excerpts show the first paragraph of each risk.", ""]
    for doc in documents:
        item = doc["filing"]
        rows = {row["id"]: row for row in doc["passages"]}
        lines.extend([f"## [{item['ticker']} · {item['period_end']}]({doc['section_url']})", ""])
        for topic in doc["tree"]["topics"]:
            lines.extend([f"### {topic['title']}", ""])
            for risk in topic["risks"]:
                first = next(rows[key] for key in risk["passage_ids"]
                             if rows[key]["kind"] == "paragraph")
                text = first["text"]
                excerpt = text if len(text) <= 180 else text[:180].rsplit(" ", 1)[0] + "…"
                lines.extend([f"**{risk['title']}**", "", f"> {excerpt}", "",
                              f"Heading `{risk['id']}` · Excerpt `{first['id']}`", ""])
    path = root / "review.md"
    root.mkdir(parents=True, exist_ok=True)
    atomic_write(path, "\n".join(lines).encode())
    return path


def main() -> int:
    configure_logging()
    try:
        documents = []
        with httpx.Client() as client:
            cache = Downloader(client)
            for item in read_manifest():
                path = cache.acquire(item, offline=True)
                documents.append(parse_filing(item, path.read_bytes()))
        # Check the complete batch before publishing any result.
        for doc in documents:
            path = save_document(doc)
            topics = doc["tree"]["topics"]
            LOG.info("%s | %d topics, %d risks, %d paragraphs", path,
                     len(topics), sum(len(t["risks"]) for t in topics),
                     sum(p["kind"] == "paragraph" for p in doc["passages"]))
        LOG.info("Review file %s", save_review(documents))
    except (ValueError, OSError) as error:
        LOG.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
