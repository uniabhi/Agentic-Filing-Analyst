import hashlib
import json
import re

import pytest
from lxml import html

from filing_analyst.ingestion.download import RAW
from filing_analyst.ingestion.manifest import read_manifest
from filing_analyst.ingestion.parse import parse_filing, save_document, save_review

MSFT = next(f for f in read_manifest() if f.ticker == "MSFT")
GOOG = next(f for f in read_manifest() if f.ticker == "GOOG")
START = '<p id="risks">ITEM 1A. RIS<span>K FACTORS</span></p>'
END = "<p>ITEM 1B. UNRESOLVED STAFF COMMENTS</p>"
BODY = """
<p>Introduction</p>
<p>RISKS RELATING TO THE EVOLUTION OF OUR BUSINESS</p>
<p><strong>Cloud</strong><b> demand</b>. We supply cloud</p>
<p>17</p><p>PART I</p><p>Item 1A</p>
<p>services.<ix:hidden>bad</ix:hidden><script>bad</script></p>
<p><b><i>Operations</i></b></p>
<p><b>AI:</b> <span hidden>bad</span>Costs <ix:nonNumeric>vary</ix:nonNumeric>.</p>
"""
SAMPLE = START + BODY + END


def test_microsoft_inline_headings_and_page_breaks(tmp_path):
    toc = f"<table><tr><td>{SAMPLE}</td></tr></table>"
    data = (toc + SAMPLE + "<p>Unrelated material</p>").encode()
    doc = parse_filing(MSFT, data)
    assert doc["section_url"].endswith("#risks")
    assert [p["text"] for p in doc["passages"]] == [
        "Introduction", "RISKS RELATING TO THE EVOLUTION OF OUR BUSINESS",
        "Cloud demand.", "We supply cloud services.", "Operations", "AI: Costs vary.",
    ]
    assert doc["passages"][4]["kind"] == "subheading"
    assert parse_filing(MSFT, data) == doc
    assert json.loads(save_document(doc, tmp_path).read_text(encoding="utf-8")) == doc
    review = save_review([doc], tmp_path).read_text(encoding="utf-8")
    assert doc["section_url"] in review
    assert doc["passages"][3]["id"] in review
    assert "We supply cloud services." in review


def test_alphabet_topics_bullets_and_hidden_text():
    data = """
    <div id="abc"></div>
    <div><span>ITEM 1A.</span><span>RISK FACTORS</span></div>
    <div>Introduction</div>
    <div><span style="font-weight:700">General Risks</span></div>
    <div><span style="font-weight:700;font-style:italic">Investments.</span></div>
    <div>Costs <span style="display: none">bad</span>vary.</div>
    <div>•<b>AI:</b> demand varies.</div>
    <div>ITEM 1B.UNRESOLVED STAFF COMMENTS</div>
    """.encode()
    doc = parse_filing(GOOG, data)
    assert doc["section_url"].endswith("#abc")
    assert doc["passages"][-2]["text"] == "Costs vary."
    assert doc["passages"][-1]["text"] == "• AI: demand varies."
    assert doc["passages"][-1]["section_path"][-2:] == ["General Risks", "Investments."]


@pytest.mark.parametrize("invalid", [
    START + BODY, BODY + END, START + END, SAMPLE * 2,
    SAMPLE.replace("Introduction", "ITEM 1C. CYBERSECURITY"),
    START + "<p>GENERAL RISKS</p><p>Intro</p><p><b>Empty risk.</b></p>" + END,
])
def test_incomplete_or_ambiguous_section_fails(invalid):
    with pytest.raises(ValueError):
        parse_filing(MSFT, invalid.encode())


# Reference counts from inspecting the pinned snapshot, not a general SEC rule.
COUNTS = {
    ("MSFT", "2025-06-30"): (7, 23, 80),
    ("MSFT", "2026-06-30"): (7, 26, 91),
    ("GOOG", "2024-12-31"): (5, 28, 116),
    ("GOOG", "2025-12-31"): (5, 28, 116),
}


def reference_text(root):
    """Read source blocks directly via XPath, independent of heading classification."""
    blocks = root.xpath("//p | //div[not(.//div or .//p)]")
    texts = [" ".join(node.text_content().split()) for node in blocks]
    begin, end = [i for i, t in enumerate(texts)
                  if re.fullmatch(r"ITEM 1(A\. *RISK FACTORS|B\. *UNRESOLVED STAFF COMMENTS)", t)]
    return "".join(t for t in texts[begin + 1:end]
                   if not re.fullmatch(r"\d+\.?|Table of Contents|PART I|Item 1A|Item 1B, 1C", t))


@pytest.mark.local_corpus
@pytest.mark.parametrize("item", read_manifest(), ids=lambda f: f"{f.ticker}-{f.period_end}")
def test_cached_filing(item):
    path = RAW / item.ticker / item.accession / item.download_url.split("/")[-1]
    if not path.exists():
        pytest.skip("Run the SEC downloader first to enable real filing tests")
    data = path.read_bytes()
    doc = parse_filing(item, data)
    rows = doc["passages"]
    tree = doc["tree"]
    topics = tree["topics"]
    risks = [r for t in topics for r in t["risks"]]
    assert (len(topics), len(risks), sum(r["kind"] == "paragraph" for r in rows)) == (
        COUNTS[item.ticker, item.period_end]
    )
    ids = list(tree["intro_ids"])
    for topic in topics:
        ids.extend([topic["id"], *topic["intro_ids"]])
        for risk in topic["risks"]:
            ids.extend([risk["id"], *risk["passage_ids"]])
    assert ids == [r["id"] for r in rows]
    assert len(ids) == len(set(ids))
    section = "\n".join(row["text"] for row in rows)
    for row in rows:
        assert section[row["start"]:row["end"]] == row["text"]
        assert row["sha256"] == hashlib.sha256(row["text"].encode()).hexdigest()
    root = html.fromstring(data)
    assert root.get_element_by_id(doc["section_url"].split("#")[1]) is not None
    assert re.sub(r"[\s•]", "", reference_text(root)) == re.sub(r"[\s•]", "", section)
    assert rows[0]["text"].startswith("Our operations and financial results")
    if item.ticker == "MSFT":
        assert risks[0]["title"].startswith("We face intense competition")
        assert rows[-1]["text"].endswith("worker representatives.")
        assert "agentic AI systems" in section
    else:
        assert risks[0]["title"].startswith("We generate a significant portion")
        assert rows[-1]["text"].endswith("corporate culture.")
