"""Offline tests for the vectorless mode. No provider credentials are required."""

import subprocess
import sys
from unittest.mock import Mock

import pytest

from filing_analyst.llm.gateway import GatewayError, Usage
from filing_analyst.ingestion.manifest import read_manifest
from filing_analyst.ingestion.parse import OUTPUT
from filing_analyst.rag import ask
from filing_analyst.rag.context import aggregate, read_source
from filing_analyst.retrieval.tree import Navigation, Selection, retrieve, windows

ROOT = "abc:v1:1A"
USAGE = Usage("mock", 1, False, 5, 12, 8)
TITLE = "AI systems carry risks."
TEXT = "Human review may be required."


def choice(*labels):
    return Selection(labels=list(labels)), USAGE


@pytest.fixture
def setup(monkeypatch):
    heading, body = ROOT + ":001", ROOT + ":002"
    source = {
        "filing": {"accession": "abc"}, "section_url": "https://www.sec.gov/test",
        "tree": {"id": ROOT, "intro_ids": [], "topics": [{
            "id": ROOT + ":000", "title": "Operations", "intro_ids": [],
            "risks": [{"id": heading, "title": TITLE, "passage_ids": [body]}],
        }]},
        "passages": [
            {"id": key, "text": text, "section_path": ["Operations", TITLE],
             "start": start, "end": start + len(text)}
            for key, text, start in [(ROOT + ":000", "Operations", 0),
                                     (heading, TITLE, 11), (body, TEXT, 35)]
        ],
    }
    monkeypatch.setattr(ask, "read_source", lambda _: source)
    monkeypatch.setattr(ask, "search", Mock(side_effect=AssertionError("Dense path used")))
    return Mock(), source


def run(gateway, *calls, **kwargs):
    gateway.structured.side_effect = list(calls)
    return ask.answer("What oversight?", "MSFT", 2026, None, gateway, mode="tree", **kwargs)


def draft():
    return ask.FilingAnswer(claims=[ask.Claim(statement=TEXT, source="E1")]), USAGE


def test_tree_answer_and_trace(setup):
    gateway, _ = setup
    result = run(gateway, choice("R1"), choice("P2"), draft())
    assert result.status == "answered"
    assert result.navigation.sections == [ROOT + ":001"]
    assert len(result.navigation.calls) == 2
    assert result.reported_tokens == 60
    assert result.claims[0].quote == TEXT and result.claims[0].start == 35
    assert result.evidence_ids == [ROOT + ":002"]
    first, second, last = gateway.structured.call_args_list
    assert first.kwargs == second.kwargs == {"role": "router"}
    assert TEXT not in first.args[0][1].content
    assert TEXT in second.args[0][1].content
    assert TITLE not in last.args[0][1].content


@pytest.mark.parametrize("labels", [("R999",), ("R1", "R1"), ("P2",), ("R1", "R2", "R3", "R4")])
def test_invalid_branches_abstain(setup, labels):
    gateway, _ = setup
    result = run(gateway, choice(*labels))
    assert result.status == "insufficient_evidence" and result.navigation.invalid_selection
    gateway.structured.assert_called_once()


def test_empty_menu_choice(setup):
    result = run(setup[0], choice())
    assert result.status == "insufficient_evidence"
    assert not result.navigation.invalid_selection


@pytest.mark.parametrize("labels", [("P3",), ("P1", "P2"), ("R1",)])
def test_passage_scope_and_k(setup, labels):
    result = run(setup[0], choice("R1"), choice(*labels), k=1)
    assert result.navigation.invalid_selection and not result.claims


def test_failure_preserves_previous_usage(setup):
    result = run(setup[0], choice("R1"), GatewayError("Unavailable"))
    assert result.status == "gateway_error"
    assert result.navigation.calls == [USAGE]
    assert result.reported_tokens == 20
    assert result.usage is None


@pytest.mark.parametrize("key", [ROOT, ROOT + ":002"])
def test_direct_id_skips_router(setup, key):
    gateway, _ = setup
    result = run(gateway, draft(), section_id=key)
    assert not result.navigation.calls
    gateway.structured.assert_called_once()


def test_unknown_direct_id_rejected(setup):
    gateway, _ = setup
    with pytest.raises(ValueError, match="outside"):
        run(gateway, section_id="other:v1:1A")
    gateway.structured.assert_not_called()


def test_tree_integrity(setup):
    gateway, source = setup
    source["tree"]["topics"][0]["risks"][0]["passage_ids"] = ["other"]
    with pytest.raises(ValueError, match="Invalid tree"):
        run(gateway, choice("R1"))


def test_long_text_preserves_offsets():
    row = {"id": "x", "section_path": [], "text": "One two three. " * 145, "start": 15}
    docs = list(windows(row, "abc"))
    assert len(docs) == 3
    assert " ".join(d.page_content for d in docs) == row["text"].strip()
    for doc in docs:
        left, right = doc.metadata["start"] - 15, doc.metadata["end"] - 15
        assert doc.page_content == row["text"][left:right]


def test_tree_import_is_independent():
    subprocess.run([sys.executable, "-c", """
import sys
from filing_analyst.rag import ask
assert not {"faiss", "sentence_transformers", "filing_analyst.retrieval.dense"} & set(sys.modules)
"""], check=True)


@pytest.mark.local_corpus
@pytest.mark.parametrize("item", read_manifest(), ids=lambda i: f"{i.ticker}-{i.period_end}")
def test_all_local_tree_leaves_resolve_without_model(item):
    if not (OUTPUT / item.ticker / f"{item.accession}.json").exists():
        pytest.skip("Run Phase 2 parsing first")
    source = read_source(item)
    gateway = Mock()
    for row in source["passages"]:
        hits = retrieve("lookup", source, gateway, 5, Navigation(), row["id"])
        assert hits and aggregate(hits, source)
        text = " ".join(doc.page_content for _, doc in hits)
        assert "".join(text.split()) == "".join(row["text"].split())
    gateway.structured.assert_not_called()
