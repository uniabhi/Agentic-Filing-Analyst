import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from filing_analyst.comparison import report
from filing_analyst.comparison.align import Risk, align
from filing_analyst.comparison.classify import Verdict, review_pair
from filing_analyst.graph.workflow import build_graph
from filing_analyst.llm.gateway import GatewayError, Usage

OLD = {"source_sha256": "a", "section_url": "old", "filing": {"period_end": "2025-06-30"}}
NEW = {"source_sha256": "b", "section_url": "new", "filing": {"period_end": "2026-06-30"}}


def risk(key, title="AI risks", text="Review is recommended.", vectors=((1, 0), (1, 0))):
    return Risk([{"id": key, "text": title, "start": 0},
                 {"id": key + "p", "text": text, "start": 100}], np.array(vectors, dtype=float))


def test_split_and_merge():
    shared = risk("old", "Supply quality issues", vectors=((1, 0), (1, 0), (0, 1)))
    one = risk("a", "Supply quality issues", "Supply risks.")
    two = risk("b", "Quality issues", "Quality risks.", ((.6, .8), (0, 1)))
    split = align([shared], [one, two])
    merge = align([one, two], [shared])
    assert len(split) == len(merge) == 1
    assert split[0].alignment == "possible_split"
    assert merge[0].alignment == "possible_merge"


def test_exact_and_unrelated(monkeypatch, tmp_path):
    def fake(item):
        return (OLD if item.period_end.startswith("2025") else NEW,
                [risk(item.accession)])
    monkeypatch.setattr(report, "inventory", fake)
    gateway = Mock()
    results = report.compare("MSFT", 2025, 2026, gateway, root=tmp_path)
    assert results["counts"] == {"unchanged": 1}
    gateway.structured.assert_not_called()
    assert not results["partial"]


@pytest.mark.parametrize("old,new,limit", [(2026, 2025, 1), (2024, 2026, 1), (2025, 2026, 11)])
def test_invalid_comparison(old, new, limit):
    with pytest.raises(ValueError):
        report.compare("MSFT", old, new, limit=limit)


def test_absence_requires_full_check():
    a = risk("a", "Exposure arising through foreign currency")
    b = risk("b", "Shipping constraints delay product release", vectors=((0, 1), (0, 1)))
    removed, added = align([a], [b])
    assert report.unmatched(removed, {"filing": {"accession": "b"}, "passages": b.passages},
                            1)["status"] == "removed"
    opposite = {"filing": {"accession": "a"}, "passages": a.passages}
    assert report.unmatched(added, opposite, 1)["status"] == "added"
    opposite["passages"] += [{"text": b.title}]
    result = report.unmatched(added, opposite, 1)
    assert result["status"] == "unresolved"
    assert result["coverage"]["passages_checked"] == 3


@pytest.fixture
def pair():
    return align([risk("a")], [risk("b", text="Review is required.")])[0]


def gateway_for(old_label="O2", new_label="N2"):
    gateway = Mock()
    gateway.settings = SimpleNamespace(generator_model="test", fallback_model="backup")
    gateway.structured.return_value = (
        Verdict(status="modified", summary="Review is now required.",
                old_label=old_label, new_label=new_label),
        Usage("test", 1, False, 100, 45, 15),
    )
    return gateway


def test_recheck_cached_output(pair, tmp_path):
    gateway = gateway_for()
    budget = {"limit": 1, "calls": 0, "tokens": 0}
    review_pair(pair, OLD, NEW, gateway, budget, tmp_path)
    cache = next(tmp_path.glob("*.json"))
    data = json.loads(cache.read_bytes())
    data["verdict"]["summary"] = "You should buy MSFT."
    cache.write_text(json.dumps(data), encoding="utf8")
    assert review_pair(pair, OLD, NEW, gateway, budget, tmp_path) == {
        "status": "unresolved", "reason": "unsafe_output"
    }
    gateway.structured.assert_called_once()


def test_source_quotes_and_resume(pair, tmp_path):
    gateway = gateway_for()
    budget = {"limit": 1, "calls": 0, "tokens": 0}
    row = review_pair(pair, OLD, NEW, gateway, budget, tmp_path)
    assert row["status"] == "modified"
    assert row["old_evidence"]["citation_id"] == "ap"
    assert row["new_evidence"]["quote"] == "Review is required."
    assert row["new_evidence"]["start"] == 100
    assert budget == {"limit": 1, "calls": 1, "tokens": 60}
    assert review_pair(pair, OLD, NEW, gateway, budget, tmp_path)["reason"] == "cached"
    changed = {**NEW, "source_sha256": "different"}
    assert review_pair(pair, OLD, changed, gateway, budget, tmp_path)["status"] == "pending"
    gateway.structured.assert_called_once()


@pytest.mark.parametrize("left,right", [("N1", "O1"), ("O8", "N2"), ("O1", "N1")])
def test_invalid_support(pair, tmp_path, left, right):
    row = review_pair(pair, OLD, NEW, gateway_for(left, right),
                      {"limit": 1, "calls": 0, "tokens": 0}, tmp_path)
    assert row["status"] == "unresolved" and not list(tmp_path.iterdir())


def test_failure_is_unresolved(pair, tmp_path):
    gateway = gateway_for()
    gateway.structured.side_effect = GatewayError("offline")
    row = review_pair(pair, OLD, NEW, gateway, {"limit": 1, "calls": 0}, tmp_path)
    assert row["reason"] == "gateway_error" and row["status"] == "unresolved"


def test_graph_comparison(monkeypatch, tmp_path):
    fake = Mock(return_value={"ticker": "MSFT", "rows": [{"alignment": "pair"}], "partial": True})
    monkeypatch.setattr(report, "compare", fake)
    monkeypatch.setattr(report, "save", lambda data: tmp_path / "report.md")
    gateway = Mock()
    state = build_graph(gateway).invoke({"question": "Compare MSFT FY2026 to FY2025"})
    assert state["selected"] == {"ticker": "MSFT", "start": 2025, "end": 2026}
    assert state["status"] == "partial"
    assert state["result"]["preview"] == [{"alignment": "pair"}]
    gateway.structured.assert_not_called()


@pytest.mark.parametrize("q", ["Compare MSFT FY2023 and FY2024", "MSFT FY2026 vs GOOG FY2025"])
def test_invalid_scope(q):
    assert build_graph(None).invoke({"question": q})["status"] == "clarification"


def test_percentage_bounds_are_not_directional(tmp_path):
    a = risk("a", text="Over 75% of revenue came from ads.")
    b = risk("b", text="More than 70% of revenue came from ads.")
    group = align([a], [b])[0]
    gateway = gateway_for()
    gateway.structured.return_value[0].summary = "The percentage declined."
    result = review_pair(group, OLD, NEW, gateway, {"limit": 1, "calls": 0, "tokens": 0}, tmp_path)
    assert result["reason"] == "percentage_bounds"
    assert result["status"] == "unresolved" and "declined" not in result["summary"]


def test_invented_number_rejected(pair, tmp_path):
    gateway = gateway_for()
    gateway.structured.return_value[0].summary = "Costs rose by 55%."
    result = review_pair(pair, OLD, NEW, gateway, {"limit": 1, "calls": 0, "tokens": 0}, tmp_path)
    assert result["reason"] == "unsupported_number"


@pytest.mark.local_corpus
@pytest.mark.parametrize("ticker,start,counts", [("MSFT", 2025, (23, 26)), ("GOOG", 2024, (28, 28))])
def test_local_inventory_coverage(ticker, start, counts, tmp_path):
    from filing_analyst.retrieval.dense import ROOT
    from filing_analyst.rag.context import read_source

    items = [report.resolve(ticker, year) for year in (start, start + 1)]
    if not all((ROOT / f"{item.accession}.faiss").exists() for item in items):
        pytest.skip("Build local FAISS indexes first")
    result = report.compare(ticker, start, start + 1, query="AI")
    assert result["pairs_scored"] == counts[0] * counts[1]
    assert result["budget"]["calls"] == 0
    assert result["partial"]
    for item, key, count in zip(items, ("old", "new"), counts):
        source = read_source(item)
        expected = {p["id"] for p in source["passages"] if p["kind"] == "risk"}
        refs = [ref for row in result["rows"] for ref in row[key]]
        assert len(refs) == count
        assert {ref["citation_id"] for ref in refs} == expected
        assert all(ref["url"] == source["section_url"] for ref in refs)
    path = report.save(result, tmp_path)
    assert "-offline" in path.name and path.with_suffix(".json").is_file()


def test_failure_does_not_block_next_pair(monkeypatch, tmp_path):
    def inventory(item):
        old = item.period_end.startswith("2025")
        text = "Review recommended." if old else "Review required."
        return (OLD if old else NEW, [
            risk(item.accession + "a", "AI risks", text),
            risk(item.accession + "b", "Logistics", text, ((0, 1), (0, 1))),
        ])

    monkeypatch.setattr(report, "inventory", inventory)
    gateway = gateway_for()
    gateway.structured.side_effect = GatewayError("Unavailable")
    first = report.compare("MSFT", 2025, 2026, gateway, limit=1, root=tmp_path)
    report.save(first, tmp_path)
    gateway.structured.side_effect = None
    second = report.compare("MSFT", 2025, 2026, gateway, limit=1, root=tmp_path)
    assert [r["reason"] for r in second["rows"]] == ["retry_later", "model"]
    assert second["budget"]["calls"] == 1


def test_oversized_pair_is_not_truncated(pair, tmp_path):
    pair.old[0].passages[1]["text"] = "exposure " * 1800
    gateway = gateway_for()
    row = review_pair(pair, OLD, NEW, gateway, {"limit": 1, "calls": 0}, tmp_path)
    assert row["reason"] == "context_limit"
    gateway.structured.assert_not_called()
