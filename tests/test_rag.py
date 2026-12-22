from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

from filing_analyst.llm.gateway import GatewayError, Usage
from filing_analyst.rag import ask
from filing_analyst.rag.context import aggregate

TEXT = "Oversight may be needed for autonomous systems."
SOURCE = {"filing": {"accession": "abc"}, "section_url": "https://www.sec.gov/test",
          "passages": [{"id": "abc:1", "text": TEXT, "start": 10, "end": 10 + len(TEXT)}]}


def hit(start, end, score=0.7):
    return score, Document(page_content=TEXT[start:end], metadata={
        "citation_id": "abc:1", "accession": "abc", "start": start + 10, "end": end + 10,
    })


def test_merge_out_of_order_and_duplicates():
    rows = aggregate([hit(8, 25), hit(0, 11, .9), hit(8, 25), hit(23, len(TEXT))], SOURCE)
    assert len(rows) == 1 and rows[0].text == TEXT and rows[0].score == .9


def test_disjoint_windows_keep_gap():
    assert len(aggregate([hit(0, 5), hit(10, 15)], SOURCE)) == 2


@pytest.mark.parametrize("key,value", [("citation_id", "fake"), ("accession", "other"),
                                        ("start", 9), ("end", 19)])
def test_bad_source(key, value):
    row = hit(0, 10)
    row[1].metadata[key] = value
    with pytest.raises(ValueError):
        aggregate([row], SOURCE)


@pytest.fixture
def setup(monkeypatch):
    search = Mock(return_value=[hit(0, 23), hit(13, len(TEXT))])
    monkeypatch.setattr(ask, "search", search)
    monkeypatch.setattr(ask, "read_source", lambda item: SOURCE)
    return search, Mock()


def run(gateway, *claims):
    usage = Usage("test", 1, False, 12, 40, 20)
    gateway.structured.return_value = ask.FilingAnswer(claims=list(claims)), usage
    return ask.answer("What oversight?", "MSFT", 2026, None, gateway)


def test_citations_and_usage(setup):
    _, gateway = setup
    result = run(gateway, ask.Claim(statement=TEXT, source="E1"))
    assert result.status == "answered"
    assert result.retrieved == 2 and result.evidence_count == 1
    assert result.claims[0].citation_id == "abc:1"
    assert result.claims[0].start == 10
    assert result.claims[0].quote == TEXT
    assert result.usage.input_tokens == 40
    assert TEXT in gateway.structured.call_args.args[0][1].content
    assert result.model_dump_json()


@pytest.mark.parametrize("source", ["E2", "E1,E2", " "])
def test_reject_whole_draft_on_bad_citation(setup, source):
    _, gateway = setup
    result = run(gateway, ask.Claim(statement=TEXT, source="E1"),
                 ask.Claim(statement="Unsupported", source=source))
    assert result.status == "invalid_citation" and not result.claims


def test_empty_retrieval_skips_generation(setup):
    search, gateway = setup
    search.return_value = []
    assert run(gateway).status == "insufficient_evidence"
    gateway.structured.assert_not_called()


def test_model_abstention(setup):
    assert run(setup[1]).status == "insufficient_evidence"


def test_provider_error(setup):
    gateway = setup[1]
    gateway.structured.side_effect = GatewayError("Unavailable")
    assert run(gateway).status == "gateway_error"


def test_quote_is_copied_from_selected_sentence(setup, monkeypatch):
    search, gateway = setup
    text = "First point. Second point."
    source = {**SOURCE, "passages": [{"id": "abc:1", "text": text, "start": 10,
                                      "end": 10 + len(text)}]}
    monkeypatch.setattr(ask, "read_source", lambda item: source)
    _, doc = hit(0, len(text))
    doc.page_content = text
    search.return_value = [(0.9, doc)]
    result = run(gateway, ask.Claim(statement="Second point.", source="E2"))
    assert result.claims[0].start == 23
    assert result.claims[0].quote == "Second point."
