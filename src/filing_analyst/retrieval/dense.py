"""Build and query a separate cosine index for each filing."""

import argparse
import hashlib
import json
from pathlib import Path

import faiss
import numpy as np
from langchain_core.documents import Document

from filing_analyst.config import PROJECT_ROOT
from filing_analyst.ingestion.download import atomic_write
from filing_analyst.ingestion.manifest import read_manifest, resolve
from filing_analyst.ingestion.parse import OUTPUT
from .chunks import LIMIT, OVERLAP, chunks

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DIM = 384
ROOT = PROJECT_ROOT / "data" / "indexes" / "dense-v1"


def load_model():
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        model = SentenceTransformer(MODEL, revision=REVISION, device="cpu", local_files_only=True)
    except OSError:
        model = SentenceTransformer(MODEL, revision=REVISION, device="cpu")
    if model.max_seq_length < LIMIT:
        raise ValueError("Encoder token limit is too small")
    return model


def vectors(model, texts):
    matrix = np.ascontiguousarray(model.encode(
        texts, normalize_embeddings=True, batch_size=16, show_progress_bar=False
    ), dtype=np.float32)
    if matrix.shape != (len(texts), DIM) or not np.allclose(
        np.linalg.norm(matrix, axis=1), 1, atol=1e-5
    ):
        raise ValueError("Expected normalized 384-dimensional embeddings")
    return matrix


def fingerprint(data):
    config = f"{MODEL}:{REVISION}:{LIMIT}:{OVERLAP}:v1"
    return hashlib.sha256(config.encode() + data).hexdigest()


def build(item, model, source=OUTPUT, root=ROOT):
    data = (source / item.ticker / f"{item.accession}.json").read_bytes()
    doc = json.loads(data)
    if any(doc["filing"][k] != getattr(item, k) for k in ("accession", "ticker", "period_end")):
        raise ValueError("Filing identity mismatch")
    rows = list(chunks(doc, model.tokenizer))
    if not rows:
        raise ValueError("No chunks to index")
    matrix = vectors(model, [r.metadata["prefix"] + r.page_content for r in rows])
    index = faiss.IndexFlatIP(DIM)
    index.add(matrix)
    binary = faiss.serialize_index(index).tobytes()
    payload = {
        "fingerprint": fingerprint(data), "index_sha256": hashlib.sha256(binary).hexdigest(),
        "rows": [r.model_dump(include={"metadata", "page_content"}) for r in rows],
    }
    root.mkdir(parents=True, exist_ok=True)
    atomic_write(root / f"{item.accession}.faiss", binary)
    atomic_write(root / f"{item.accession}.json", json.dumps(payload, ensure_ascii=False).encode())
    return index.ntotal


def load_index(item, source=OUTPUT, root=ROOT):
    data = (source / item.ticker / f"{item.accession}.json").read_bytes()
    meta = json.loads((root / f"{item.accession}.json").read_bytes())
    binary = (root / f"{item.accession}.faiss").read_bytes()
    if (meta["fingerprint"] != fingerprint(data)
            or meta["index_sha256"] != hashlib.sha256(binary).hexdigest()):
        raise ValueError("Stale or damaged index. Run build again.")
    index = faiss.deserialize_index(np.frombuffer(binary, dtype=np.uint8).copy())
    rows = [Document(**row) for row in meta["rows"]]
    if (index.d != DIM or index.ntotal != len(rows) or index.metric_type != faiss.METRIC_INNER_PRODUCT
            or any(r.metadata["accession"] != item.accession for r in rows)):
        raise ValueError("Index and metadata disagree")
    return index, rows


def search(query: str, ticker: str, year: int, model, k=5, *, source=OUTPUT, root=ROOT):
    if not query.strip() or k < 1 or len(model.tokenizer.encode(query)) > model.max_seq_length:
        raise ValueError("Provide a nonempty query within the model limit and a positive k")
    index, rows = load_index(resolve(ticker, year), source, root)
    scores, ids = index.search(vectors(model, [query]), min(k, index.ntotal))
    return [(float(score), rows[i]) for score, i in zip(scores[0], ids[0])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build")
    ask = commands.add_parser("search")
    ask.add_argument("ticker")
    ask.add_argument("year", type=int)
    ask.add_argument("query")
    ask.add_argument("-k", type=int, default=5)
    args = parser.parse_args()
    try:
        model = load_model()
        if args.command == "build":
            for item in read_manifest():
                count = build(item, model)
                print(item.ticker, item.period_end, count, "indexed chunks", flush=True)
        else:
            for score, doc in search(args.query, args.ticker, args.year, model, args.k):
                print(f"{score:.4f} {doc.metadata['citation_id']}\n{doc.page_content}\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
