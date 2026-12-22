import json
import re

import numpy as np
import pytest

from filing_analyst.retrieval.dense import build, load_index, resolve, search, vectors
from filing_analyst.retrieval.chunks import LIMIT, OVERLAP, chunks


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
