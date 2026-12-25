import json
import re
from functools import partial
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from filing_analyst.api.main import create_app
from filing_analyst.graph import tools
from filing_analyst.graph.routing import Decision
from filing_analyst.ingestion.parse import parse_filing, save_document
from filing_analyst.llm.gateway import Usage
from filing_analyst.rag import context
from filing_analyst.rag.ask import Claim, FilingAnswer
from filing_analyst.retrieval import dense
from filing_analyst.retrieval.dense import build, load_index, resolve, search, vectors
from filing_analyst.retrieval.chunks import LIMIT, OVERLAP, chunks
from filing_analyst.retrieval.tree import Selection


class Tokenizer:
    def __call__(self, text, **kwargs):
        return {"offset_mapping": [m.span() for m in re.finditer(r"\S+", text)]}

    def encode(self, text):
        return ["start", *text.split(), "end"]


class Encoder:
    tokenizer = Tokenizer()
    max_seq_length = 256

    def encode(self, texts, **kwargs):
        array = np.zeros((len(texts), 384), dtype=np.float32)
        for i, text in enumerate(texts):
            array[i, int("cloud" in text)] = 1
        return array


def sample(item):
    return {
        "filing": vars(item), "section_url": item.download_url,
        "passages": [
            {"id": f"{item.accession}:{i}", "kind": "paragraph", "start": 0,
             "section_path": [item.ticker, item.period_end, "1A", "General", "Business"],
             "text": text}
            for i, text in enumerate(["tax policy", "cloud computing"])
        ],
    }


def test_chunk_windows():
    doc = sample(resolve("MSFT", 2025))
    content = " ".join(map(str, range(520)))
    doc["passages"][0]["text"] = content
    rows = list(chunks(doc, Tokenizer()))
    assert len(rows) == 4
    assert rows[-1].page_content == "cloud computing"
    assert rows[0].page_content.split()[-OVERLAP:] == rows[1].page_content.split()[:OVERLAP]
    assert rows[-2].page_content.endswith("519")
    for row in rows[:-1]:
        meta = row.metadata
        assert meta["tokens"] <= LIMIT
        assert row.page_content == content[meta["start"]:meta["end"]]


def test_boundary_retokenization():
    class Expanded(Tokenizer):
        def encode(self, text):
            return super().encode(text) + (["extra"] if len(text.split()) > 100 else [])

    doc = sample(resolve("GOOG", 2024))
    doc["passages"][0]["text"] = " ".join(map(str, range(380)))
    rows = list(chunks(doc, Expanded()))
    assert max(r.metadata["tokens"] for r in rows) == LIMIT
    assert rows[1].page_content.endswith("379")
    assert rows[0].page_content.split()[-OVERLAP:] == rows[1].page_content.split()[:OVERLAP]


@pytest.fixture
def files(tmp_path):
    source, root = tmp_path / "parsed", tmp_path / "indexes"
    for ticker, year in [("MSFT", 2025), ("MSFT", 2026), ("GOOG", 2025)]:
        item = resolve(ticker, year)
        path = source / ticker / f"{item.accession}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(sample(item)), encoding="utf8")
        assert build(item, Encoder(), source, root) == 2
    return source, root


def test_persisted_cosine_search(files):
    source, root = files
    results = search("cloud", "msft", 2026, Encoder(), source=source, root=root)
    assert [score for score, _ in results] == [1, 0]
    assert results[0][1].page_content == "cloud computing"
    assert all(doc.metadata["ticker"] == "MSFT" and doc.metadata["period_end"] == "2026-06-30"
               for _, doc in results)


@pytest.mark.parametrize("query,year,k", [("", 2025, 2), ("x", 2024, 2),
                                          ("x", 2025, 0), ("x " * 256, 2025, 1)])
def test_invalid_search(query, year, k):
    with pytest.raises(ValueError):
        search(query, "MSFT", year, Encoder(), k)


@pytest.mark.parametrize("damage", ["index", "source"])
def test_reject_stale_index(files, damage):
    source, root = files
    item = resolve("MSFT", 2025)
    if damage == "index":
        (root / f"{item.accession}.faiss").write_bytes(b"broken")
    else:
        (source / "MSFT" / f"{item.accession}.json").write_text("{}")
    with pytest.raises(ValueError, match="Stale"):
        load_index(item, source, root)


def test_invalid_normalization():
    model = Encoder()
    model.encode = lambda *args, **kwargs: np.zeros((1, 384))
    with pytest.raises(ValueError, match="normalized"):
        vectors(model, ["test"])


@pytest.mark.parametrize("mode", ["dense", "tree"])
def test_html_to_api_citation_round_trip(mode, tmp_path, monkeypatch):
    """Both real retrieval paths must return the same resolvable, exact sentence."""
    item = resolve("MSFT", 2026)
    quote = "Our cloud capacity may be limited."
    html = f"""
        <p id="risks">Item 1A. Risk Factors</p>
        <p>BUSINESS RISKS</p>
        <p><b>Capacity constraints.</b></p>
        <p>{quote}</p>
        <p>Item 1B. Unresolved Staff Comments</p>
        <p>Outside the section.</p>
    """
    parsed = tmp_path / "parsed"
    document = parse_filing(item, html.encode())
    save_document(document, parsed)
    monkeypatch.setattr(context, "OUTPUT", parsed)
    encoder = Mock(return_value=Encoder())
    monkeypatch.setattr(tools, "encoder", encoder)
    usage = Usage("test", 1, False, 1, 2, 3)
    responses = [(Decision(route=mode, query="cloud risks", reason="Test"), usage)]
    if mode == "dense":
        index = tmp_path / "indexes"
        build(item, Encoder(), parsed, index)
        monkeypatch.setattr(dense, "search", partial(search, source=parsed, root=index))
    else:
        responses.extend([(Selection(labels=["R1"]), usage), (Selection(labels=["P2"]), usage)])
    responses.append((FilingAnswer(claims=[Claim(statement=quote, source="E1")]), usage))
    gateway = Mock()
    gateway.structured.side_effect = responses
    app = create_app(root=tmp_path / "api", keys=[])
    app.state.services.gateway = gateway
    with TestClient(app) as client:
        response = client.post("/ask", json={"question": "What cloud risks does MSFT face in FY2026?"})
        assert response.status_code == 200
        answer, = response.json()["answers"]
        assert (answer["status"], answer["mode"]) == ("answered", mode)
        claim, = answer["claims"]
        assert claim["citation_id"] == document["passages"][-1]["id"]
        evidence = client.get("/evidence/" + claim["citation_id"]).json()
        assert evidence["period_end"] == item.period_end
        assert evidence["url"] == claim["url"] == item.download_url + "#risks"
        assert evidence["excerpt"] == claim["quote"] == quote
        text = "\n".join(row["text"] for row in document["passages"])
        assert text[claim["start"]:claim["end"]] == quote
    assert encoder.call_count == int(mode == "dense")
    assert gateway.structured.call_count == len(responses)
