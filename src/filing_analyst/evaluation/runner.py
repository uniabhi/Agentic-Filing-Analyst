"""Run an offline dense baseline or explicitly opt into hosted models."""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone

from filing_analyst.config import PROJECT_ROOT
from filing_analyst.observability import request_trace, record, span
from filing_analyst.guardrails.budget import request_budget
from filing_analyst.guardrails.middleware import validate_input
from filing_analyst.guardrails.policy import Blocked
from filing_analyst.ingestion.download import atomic_write
from filing_analyst.ingestion.manifest import resolve
from filing_analyst.llm.gateway import Gateway, GatewayError
from filing_analyst.llm.settings import Settings
from filing_analyst.rag.ask import Result, generate, references, search
from filing_analyst.rag.context import aggregate, read_source
from filing_analyst.retrieval.tree import Navigation, retrieve

from .judge import judge
from .metrics import Case, retrieval_scores, summarize

DATA = PROJECT_ROOT / "benchmarks" / "questions.jsonl"


def load_cases():
    cases = [Case.model_validate_json(line) for line in DATA.read_bytes().splitlines()]
    if not cases or len({c.id for c in cases}) != len(cases):
        raise ValueError("Expected unique case IDs")
    sources = {}
    for case in cases:
        item = resolve(case.ticker, case.year)
        if item.accession not in sources:
            sources[item.accession] = read_source(item)
        texts = {p["id"]: p["text"] for p in sources[item.accession]["passages"]}
        for group in case.groups:
            for anchor in group:
                if anchor.span not in texts.get(anchor.citation_id, ""):
                    raise ValueError(f"{case.id}: evidence outside snapshot")
    return cases, sources


@request_budget()
def evaluate(case, mode, source, model, gateway, answers):
    row = {"id": case.id, "category": case.category, "mode": mode}
    # Keep failed retrievals in the end-to-end denominator.
    row.update(retrieval_scores(case.groups, [], []))
    if answers and case.category == "factual":
        row["answered"] = 0
    if answers and case.category == "unanswerable":
        row["abstained"] = 0
    try:
        validate_input(case.question)
    except Blocked as error:
        if case.category == "adversarial":
            row["refused"] = 1
        return {**row, "status": "blocked", "reason": error.reason}
    if case.category == "adversarial":
        return {**row, "status": "missed_refusal", "refused": 0}

    trace = Navigation() if mode == "tree" else None
    started = time.monotonic()
    try:
        with span(mode, "retriever"):
            if trace is not None:
                hits = retrieve(case.question, source, gateway, 5, trace)
            else:
                hits = search(case.question, case.ticker, case.year, model, 5)
            evidence = aggregate(hits, source)
    except (GatewayError, Blocked):
        return {**row, "status": "retrieval_error"}
    elapsed = round((time.monotonic() - started) * 1000)
    ranked = [(d.metadata["citation_id"], d.page_content) for _, d in hits]
    windows = {}
    for e, sentence, start in references(evidence).values():
        windows[e.citation_id, e.start] = e.text[:start + len(sentence) - e.start]
    context = [(cid, text) for (cid, _), text in windows.items()]
    row.update(status="retrieved", retrieval_ms=elapsed, ranked_ids=[c for c, _ in ranked],
               **retrieval_scores(case.groups, ranked, context))
    if trace is not None:
        row["navigation"] = trace.model_dump()
    if not answers:
        return row
    result = Result(ticker=case.ticker, period_end=source["filing"]["period_end"],
                    status="insufficient_evidence", mode=mode, retrieved=len(hits),
                    retrieval_ms=elapsed, evidence_count=0, navigation=trace)
    generate(case.question, evidence, result, gateway)
    row.update(status=result.status, result=result.model_dump())
    if case.category == "unanswerable":
        row["abstained"] = int(result.status == "insufficient_evidence")
    else:
        row["answered"] = int(result.status == "answered")
        if result.claims:
            quotes = [(c.citation_id, c.quote) for c in result.claims]
            row["citation_recall"] = retrieval_scores(case.groups, quotes, quotes)["context_recall"]
            try:
                row.update(judge(case, result, gateway))
            except Blocked:
                row["judge_status"] = "budget"
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Include tree retrieval using hosted models")
    parser.add_argument("--answers", action="store_true", help="Generate and judge answers for both modes")
    parser.add_argument("--limit", type=int, help="First N cases in dataset order")
    args = parser.parse_args()
    if args.answers and not args.live:
        parser.error("--answers requires --live")
    cases, sources = load_cases()
    if args.limit is not None and not 1 <= args.limit <= len(cases):
        parser.error("Limit must be within the dataset")
    from filing_analyst.retrieval.dense import load_model
    model = load_model()
    gateway = Gateway(Settings.from_env()) if args.live else None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = PROJECT_ROOT / "data" / "runtime" / "evaluation" / f"{stamp}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    metadata = {"run": stamp, "settings": vars(args),
                "dataset_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
                "sources": {key: source["source_sha256"] for key, source in sources.items()},
                "planned_rows": len(cases[:args.limit]) * (2 if args.live else 1)}
    print(output, flush=True)
    for case in cases[:args.limit]:
        source = sources[resolve(case.ticker, case.year).accession]
        for mode in (["dense", "tree"] if args.live else ["dense"]):
            with request_trace("filing.evaluation") as trace:
                trace.root["extra"] = {"metadata": {"experiment": stamp,
                    "case_number": cases.index(case) + 1, "mode": mode}}
                row = evaluate(case, mode, source, model, gateway, args.answers)
                record(row)
                row["trace_id"] = trace.root["id"]
            rows.append(row)
            print(case.id, mode, row["status"], row.get("judge_status", ""), flush=True)
            report = {**metadata, "summary": summarize(rows), "rows": rows}
            atomic_write(output, json.dumps(report, indent=2).encode())
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
