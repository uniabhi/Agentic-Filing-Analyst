"""Offline development measurements. Run from the repository root with UV."""
import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from statistics import median
from time import perf_counter

from filing_analyst.comparison.report import compare
from filing_analyst.config import PROJECT_ROOT
from filing_analyst.ingestion.download import atomic_write
from filing_analyst.ingestion.manifest import resolve
from filing_analyst.retrieval.dense import MODEL, REVISION, load_model, search

from .metrics import summarize
from .runner import DATA, evaluate, load_cases

RUNTIME = PROJECT_ROOT / "data" / "runtime" / "evaluation"
PAIRS = (("MSFT", 2025, 2026), ("GOOG", 2024, 2025))


def latency(values):
    """Median and nearest-rank p95 in milliseconds. Never impute missing times."""
    measured = sorted(x for x in values if x is not None)
    if not measured:
        return {"n": 0, "p50": None, "p95": None}
    return {"n": len(measured), "p50": round(median(measured), 2),
            "p95": measured[math.ceil(.95 * len(measured)) - 1]}


def metadata(sources):
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL,
            text=True, timeout=3).strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    return {
        "run": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"),
        "base_commit": revision,
        "dataset_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "sources": {key: value["source_sha256"] for key, value in sources.items()},
        "embedding": MODEL, "revision": REVISION, "device": "cpu",
        "platform": platform.system(), "python": platform.python_version(),
        "packages": {name: version(name) for name in ("faiss-cpu", "torch", "sentence-transformers")},
    }


def check_snapshot(reference, current):
    if any(reference[k] != current[k] for k in ("dataset_sha256", "sources")):
        raise ValueError("Dataset or filing snapshot differs from the saved pilot")


def check_inventory(report, sources):
    """Coverage counts inventory entries, not the semantic correctness of pairings."""
    verified = 0
    for side in ("old", "new"):
        period = report[side + "_period"]
        item = resolve(report["ticker"], int(period[:4]))
        src = sources[item.accession]
        expected = {p["id"]: p for p in src["passages"] if p["kind"] == "risk"}
        refs = [ref for row in report["rows"] for ref in row[side]]
        if (period != item.period_end or len(refs) != len(expected)
                or {ref["citation_id"] for ref in refs} != set(expected)):
            raise ValueError("Missing, duplicate or wrong-period disclosure")
        for ref in refs:
            passage = expected[ref["citation_id"]]
            if (ref["url"] != src["section_url"] or ref["quote"] != passage["text"]
                    or any(ref[key] != passage[key] for key in ("start", "end"))):
                raise ValueError("Disclosure does not match the original passage")
        verified += len(refs)
    return verified


def profile_pair(pair, sources, repeats):
    samples = []
    baseline = compare(*pair, limit=0)
    verified = check_inventory(baseline, sources)
    for _ in range(repeats):
        start = perf_counter()
        report = compare(*pair, limit=0)
        samples.append(round(1000 * (perf_counter() - start), 2))
        if report != baseline or report["budget"]["calls"]:
            raise ValueError("Offline comparison changed across repetitions")
    return {"ticker": baseline["ticker"], "periods": [baseline["old_period"], baseline["new_period"]],
            "headings_verified": verified, "pairs_scored": baseline["pairs_scored"],
            "groups": len(baseline["rows"]), "counts": baseline["counts"],
            "alignment": dict(Counter(r["alignment"] for r in baseline["rows"])),
            "samples_ms": samples, "latency_ms": latency(samples)}


def profile(cases, sources, model, repeats):
    # Time warm requests with the model resident. Each query reopens its FAISS partition.
    factual = [c for c in cases if c.category == "factual"]
    warm = factual[0]
    search(warm.question, warm.ticker, warm.year, model, 5)
    rows = []
    for case in cases:
        if case.category == "unanswerable":
            continue  # Returning chunks alone says nothing about abstention.
        source = sources[resolve(case.ticker, case.year).accession]
        attempts = [evaluate(case, "dense", source, model, None, False)
                    for _ in range(repeats if case.category == "factual" else 1)]
        samples = [row.pop("retrieval_ms", None) for row in attempts]
        if any(row != attempts[0] for row in attempts):
            raise ValueError(f"Unstable ranking or scores on {case.id}")
        if attempts[0].get("recall_at_5", 1) < 1 and attempts[0]["status"] == "retrieved":
            # Diagnose misses outside the timed loop without changing the cutoff.
            hits = search(case.question, case.ticker, case.year, model, 100)
            attempts[0]["group_ranks_at_100"] = [
                next((i for i, (_, doc) in enumerate(hits, 1)
                      if any(a.citation_id == doc.metadata["citation_id"]
                             and a.span in doc.page_content for a in group)), None)
                for group in case.groups]
        rows.append({**attempts[0], "samples_ms": [x for x in samples if x is not None]})
    scored = [r for r in rows if r["category"] == "factual"]
    return {"rows": rows, "summary": summarize(rows)["dense"],
            "misses": [r["id"] for r in scored if r["recall_at_5"] < 1],
            "latency_ms": latency(t for row in scored for t in row["samples_ms"])}


def save_public(report, name, publish):
    RUNTIME.mkdir(parents=True, exist_ok=True)
    path = RUNTIME / f"{name}-{report['run']}.json"
    data = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    atomic_write(path, data)
    if publish:
        atomic_write(DATA.with_name(name + ".json"), data)
    print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--publish", action="store_true", help="Refresh benchmarks/performance.json locally")
    args = parser.parse_args()
    if not 1 <= args.repeats <= 50:
        parser.error("--repeats must be between 1 and 50")
    os.environ.update(HF_HUB_OFFLINE="1", FILING_TRACE="off", LANGSMITH_TRACING="false",
                      LANGCHAIN_TRACING_V2="false")
    cases, sources = load_cases()
    report = metadata(sources)
    pilot = json.loads(DATA.with_name("retrieval_pilot.json").read_bytes())
    check_snapshot(pilot, report)
    start = perf_counter()
    model = load_model()
    report.update(model_load_ms=round(1000 * (perf_counter() - start), 2), repeats=args.repeats)
    report["dense"] = profile(cases, sources, model, args.repeats)
    report["comparisons"] = [profile_pair(pair, sources, args.repeats) for pair in PAIRS]
    save_public(report, "performance", args.publish)
    print("Dense retrieval (ms)", report["dense"]["latency_ms"], "Misses", report["dense"]["misses"])
    for row in report["comparisons"]:
        print(row["ticker"], row["counts"], row["latency_ms"])


if __name__ == "__main__":
    main()
