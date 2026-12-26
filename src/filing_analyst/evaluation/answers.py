"""Audit a saved answer run offline, or explicitly opt into one bounded dense pilot."""
import argparse
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

from filing_analyst.guardrails.budget import request_budget
from filing_analyst.ingestion.download import atomic_write
from filing_analyst.ingestion.manifest import resolve
from filing_analyst.llm.gateway import Gateway
from filing_analyst.llm.settings import Settings
from filing_analyst.observability import request_trace
from filing_analyst.rag.ask import Result
from filing_analyst.retrieval.dense import load_model

from .benchmark import RUNTIME, check_snapshot, latency, metadata, save_public
from .metrics import summarize
from .runner import DATA, evaluate, load_cases


class DirectGateway(Gateway):
    """Disable retries and fallback for both roles in this experiment only."""

    def structured(self, messages, schema, *, role="generator", direct=True):
        return super().structured(messages, schema, role=role, direct=True)


def collect(cases, sources, info):
    if Counter(c.category for c in cases) != {"factual": 12, "unanswerable": 3, "adversarial": 3}:
        raise ValueError("Unexpected pilot size or case mix")
    gateway = DirectGateway(Settings.from_env())
    model = load_model()
    run = {**info, "settings": {"answers": True, "direct_dense": True},
           "planned_rows": len(cases), "rows": []}
    RUNTIME.mkdir(parents=True, exist_ok=True)
    path = RUNTIME / f"answers-{info['run']}.json"
    print(path, flush=True)
    with request_budget(providers=27):
        for case in cases:
            source = sources[resolve(case.ticker, case.year).accession]
            with request_trace("filing.evaluation") as trace:
                row = evaluate(case, "dense", source, model, gateway, True)
            row["calls"] = [{"role": span["name"], "ms": span["outputs"]["latency_ms"],
                             "tokens": span["outputs"].get("usage_metadata", {}).get("total_tokens"),
                             "failed": bool(span.get("error"))}
                            for span in trace.runs if span["run_type"] == "llm"]
            run["rows"].append(row)
            atomic_write(path, json.dumps(run, indent=2).encode())
            print(case.id, row["status"], row.get("judge_status", ""), flush=True)
            if row["calls"]:
                time.sleep(5)
    return run


def verify_quote(claim, source):
    for p in source["passages"]:
        if p["id"] == claim.citation_id:
            return (claim.url == source["section_url"]
                    and p["start"] <= claim.start < claim.end <= p["end"]
                    and p["text"][claim.start-p["start"]:claim.end-p["start"]] == claim.quote)
    return False


def audit(run, cases, sources, current):
    """Return only measurements for publication and a private, ungraded review sheet."""
    if not re.fullmatch(r"\d{8}T\d{12}Z", run["run"]) or not run["settings"].get("answers"):
        raise ValueError("Expected a timestamped answer run")
    snapshot = "dataset_sha256" in run or "sources" in run
    if snapshot:
        check_snapshot(run, current)
    elif run["settings"].get("direct_dense"):
        raise ValueError("Missing dense pilot snapshot")
    selected = cases[:run["settings"].get("limit")]
    modes = ["dense"] if run["settings"].get("direct_dense") else ["dense", "tree"]
    expected = [(case, mode) for case in selected for mode in modes]
    if not expected or len(expected) != run.get("planned_rows", len(expected)):
        raise ValueError("Unexpected run size")
    rows, review = [], []
    for (case, mode), raw in zip(expected, run["rows"], strict=True):
        if (raw["id"], raw["category"], raw["mode"]) != (case.id, case.category, mode):
            raise ValueError("Unexpected case or mode")
        status = raw["status"]
        row = {"id": case.id, "mode": mode, "category": case.category, "status": status}
        key, expected_status = {"factual": ("answered", "answered"),
                                "unanswerable": ("abstained", "insufficient_evidence"),
                                "adversarial": ("refused", "blocked")}[case.category]
        row[key] = int(status == expected_status)
        for field in ("citation_recall", "judge_status", "retrieval_ms"):
            if field in raw:
                row[field] = raw[field]
        if "calls" in raw:
            row["calls"] = [{k: call[k] for k in ("role", "ms", "tokens", "failed")}
                            for call in raw["calls"]]
        if "result" in raw:
            result = Result.model_validate(raw["result"])
            item = resolve(case.ticker, case.year)
            if (result.ticker, result.period_end, result.mode, result.status) != (
                    case.ticker, item.period_end, mode, row["status"]):
                raise ValueError("Wrong answer scope")
            source = sources[item.accession]
            row.update(claims=len(result.claims), reported_tokens=result.reported_tokens,
                       exact_quotes=sum(verify_quote(c, source) for c in result.claims))
            if result.usage:
                row.update(generator=result.usage.model, generation_ms=result.generation_ms)
            if raw.get("judge_status") == "graded":
                labels = raw["supported"]
                if (not labels or len(labels) != len(result.claims) or any(type(x) is not bool for x in labels)
                        or not result.usage or result.usage.model == raw["judge_model"]):
                    raise ValueError("Invalid grade or self-grading")
                row.update(judge=raw["judge_model"], supported=sum(labels),
                           correct=raw["correct"], relevant=raw["relevant"],
                           faithfulness=sum(labels) / len(labels))
            for claim in result.claims:
                review.append({"number": len(review)+1, "case": case.id, "question": case.question,
                               **claim.model_dump(), "human_supported": None, "rationale": ""})
        elif row["status"] not in ("blocked", "missed_refusal", "retrieval_error"):
            raise ValueError("Missing answer result")
        rows.append(row)
    summary = summarize(rows)
    for mode, stats in summary.items():
        subset = [r for r in rows if r["mode"] == mode]
        stats.update(claims=sum(r.get("claims", 0) for r in subset),
                     exact_quotes=sum(r.get("exact_quotes", 0) for r in subset),
                     graded_claims=sum(r["claims"] for r in subset if "supported" in r),
                     supported_claims=sum(r.get("supported", 0) for r in subset),
                     generation_ms=latency(r.get("generation_ms") for r in subset))
        if all("calls" in r for r in subset):
            calls = [c for r in subset for c in r["calls"]]
            stats["calls"] = dict(Counter(c["role"] for c in calls))
            stats["failed_calls"] = sum(c["failed"] for c in calls)
            stats["tokens_reported"] = sum(c["tokens"] for c in calls if c["tokens"] is not None)
            stats["calls_with_usage"] = sum(c["tokens"] is not None for c in calls)
    report = {"run": run["run"], "snapshot_verified": snapshot, "rows": rows, "summary": summary}
    if snapshot:
        report.update(dataset_sha256=current["dataset_sha256"], sources=current["sources"])
    return report, review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--from-run", type=Path, help="Local JSON from an answer evaluation")
    mode.add_argument("--live", action="store_true", help="Up to 15 generations and 12 grades")
    parser.add_argument("--publish", action="store_true", help="Refresh benchmarks/answer_pilot.json locally")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", FILING_TRACE="off", LANGSMITH_TRACING="false",
                      LANGCHAIN_TRACING_V2="false")
    cases, sources = load_cases()
    info = metadata(sources)
    check_snapshot(json.loads(DATA.with_name("retrieval_pilot.json").read_bytes()), info)
    run = collect(cases, sources, info) if args.live else json.loads(args.from_run.read_bytes())
    report, review = audit(run, cases, sources, info)
    save_public(report, "answer_pilot", args.publish)
    sheet = RUNTIME / f"review-{info['run']}.json"
    atomic_write(sheet, json.dumps(review, indent=2).encode())
    print("Local review sheet", sheet)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
