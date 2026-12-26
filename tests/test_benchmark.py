"""Development benchmark regressions. All inputs are local, including the dashboard exports."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from filing_analyst.evaluation import answers, benchmark as bench
from filing_analyst.evaluation.metrics import Case, summarize
from filing_analyst.ingestion.manifest import resolve
from filing_analyst.llm.gateway import Gateway, GatewayError
from filing_analyst.observability import span

CASES = [Case.model_validate_json(line) for line in bench.DATA.read_bytes().splitlines()]
STAMP = "20261226T123456123456Z"


def test_nearest_rank_and_missing_values():
    assert bench.latency([None]) == {"n": 0, "p50": None, "p95": None}
    assert bench.latency([None, *range(20, 0, -1)]) == {"n": 20, "p50": 10.5, "p95": 19}


def test_recompute_saved_measurements():
    report = json.loads(bench.DATA.with_name("performance.json").read_bytes())
    pilot = json.loads(bench.DATA.with_name("retrieval_pilot.json").read_bytes())
    bench.check_snapshot(pilot, report)
    with pytest.raises(ValueError):
        bench.check_snapshot(pilot, {**report, "sources": {}})
    dense = report["dense"]
    assert summarize(dense["rows"])["dense"] == dense["summary"]
    assert [r["id"] for r in dense["rows"]] == [c.id for c in CASES if c.category != "unanswerable"]
    assert dense["latency_ms"] == bench.latency(t for r in dense["rows"] for t in r["samples_ms"])
    assert dense["latency_ms"]["n"] == 12 * report["repeats"]
    for pair in report["comparisons"]:
        assert pair["groups"] == sum(pair["counts"].values()) == sum(pair["alignment"].values())
        assert pair["latency_ms"] == bench.latency(pair["samples_ms"])
    saved = json.loads(bench.DATA.with_name("answer_pilot.json").read_bytes())
    for mode, stats in summarize(saved["rows"]).items():
        actual = saved["summary"][mode]
        assert all(actual[key] == value for key, value in stats.items())
        group = [r for r in saved["rows"] if r["mode"] == mode]
        assert actual["exact_quotes"] == sum(r.get("exact_quotes", 0) for r in group)
        assert actual["supported_claims"] == sum(r.get("supported", 0) for r in group)
        assert all("result" not in r and "trace_id" not in r for r in group)


def test_repetitions_change_latency_denominator_only(monkeypatch):
    case = CASES[0]
    anchor = case.groups[0][0]
    doc = SimpleNamespace(metadata={"citation_id": anchor.citation_id}, page_content=anchor.span)
    monkeypatch.setattr(bench, "search", lambda *args: [(0, doc)] * 6)
    row = {"id": case.id, "category": "factual", "mode": "dense", "recall_at_5": 0,
           "status": "retrieved"}
    stub = Mock(side_effect=[dict(row, retrieval_ms=t) for t in (3, 5)])
    monkeypatch.setattr(bench, "evaluate", stub)
    sources = {resolve(case.ticker, case.year).accession: {}}
    result = bench.profile([case, CASES[12]], sources, None, 2)
    assert result["summary"]["cases"] == 1 and result["latency_ms"]["p50"] == 4
    assert result["misses"] == [case.id]
    assert result["rows"][0]["group_ranks_at_100"] == [1]
    stub.side_effect = [dict(row), dict(row, recall_at_5=1)]
    with pytest.raises(ValueError, match="Unstable"):
        bench.profile([case], sources, None, 2)


def test_inventory_rejects_duplicates_and_wrong_offsets(monkeypatch):
    pair = bench.PAIRS[0]
    report = {"ticker": pair[0], "rows": [{"alignment": "pair"}], "pairs_scored": 1,
              "counts": {"pending": 1}, "budget": {"calls": 0}}
    sources = {}
    for side, year in zip(("old", "new"), pair[1:]):
        item = resolve(pair[0], year)
        report[side + "_period"] = item.period_end
        sources[item.accession] = {"section_url": "url", "passages": [
            dict(id=side, start=0, end=1, kind="risk", text="a")]}
        report["rows"][0][side] = [dict(citation_id=side, quote="a", start=0, end=1, url="url")]
    monkeypatch.setattr(bench, "compare", Mock(return_value=report))
    assert bench.profile_pair(pair, sources, 2)["headings_verified"] == 2
    refs = report["rows"][0]["old"]
    refs[0]["start"] = 5
    with pytest.raises(ValueError, match="original"):
        bench.check_inventory(report, sources)
    refs.append(refs[0])
    with pytest.raises(ValueError, match="duplicate"):
        bench.check_inventory(report, sources)


def test_audit_separates_quote_matching_from_claim_support():
    case = CASES[0]
    item = resolve(case.ticker, case.year)
    sources = {item.accession: {"section_url": "sec", "passages": [
        dict(id="p", text="passage", start=10, end=17)]}}
    claim = dict(statement="private", quote="ass", citation_id="p", start=11, end=14, url="sec")
    result = dict(ticker=item.ticker, period_end=item.period_end, status="answered", retrieved=1,
                  evidence_count=1, claims=[claim], retrieval_ms=3, usage=dict(model="generator",
                  attempts=1, fallback=False, latency_ms=5, input_tokens=9, output_tokens=2))
    row = dict(id=case.id, category="factual", mode="dense", status="answered", result=result,
               judge_status="graded", judge_model="judge", supported=[False], correct=0, relevant=1)
    snapshot = dict(dataset_sha256="digest", sources={})
    run = dict(run=STAMP, settings=dict(answers=True, direct_dense=True), rows=[row], **snapshot)
    report, sheet = answers.audit(run, [case], sources, snapshot)
    assert "private" not in json.dumps(report) and "judge" not in json.dumps(sheet)
    assert sheet[0]["human_supported"] is None
    stats = report["summary"]["dense"]
    assert stats["exact_quotes"] == 1 and stats["supported_claims"] == 0
    claim["start"] = 10
    assert answers.audit(run, [case], sources, snapshot)[0]["rows"][0]["exact_quotes"] == 0
    row["judge_model"] = "generator"
    with pytest.raises(ValueError, match="self-grading"):
        answers.audit(run, [case], sources, snapshot)
    run["rows"] = []
    with pytest.raises(ValueError):
        answers.audit(run, [case], sources, snapshot)


def test_direct_gateway_never_retries(monkeypatch):
    call = Mock(side_effect=GatewayError("rate limit"))
    monkeypatch.setattr(Gateway, "structured", call)
    with pytest.raises(GatewayError):
        answers.DirectGateway(None, clients={}).structured([], object, direct=False)
    call.assert_called_once_with([], object, role="generator", direct=True)


def test_live_path_with_offline_substitutes(monkeypatch, tmp_path):
    def failed(case, mode, source, model, gateway, generate):
        if case.category != "adversarial":
            with span("generator", "llm") as event:
                event["error"] = "transient"
        return dict(id=case.id, mode=mode, category=case.category,
                    status="blocked" if case.category == "adversarial" else "retrieval_error")

    monkeypatch.setattr(answers, "evaluate", failed)
    monkeypatch.setattr(answers, "DirectGateway", Mock())
    monkeypatch.setattr(answers.Settings, "from_env", Mock())
    monkeypatch.setattr(answers, "load_model", Mock())
    monkeypatch.setattr(answers.time, "sleep", Mock())
    monkeypatch.setattr(answers, "RUNTIME", tmp_path)
    sources = {resolve(c.ticker, c.year).accession: {} for c in CASES}
    info = dict(run=STAMP, dataset_sha256="digest", sources={})
    with pytest.raises(ValueError, match="size"):
        answers.collect(CASES * 2, sources, info)
    run = answers.collect(CASES, sources, info)
    assert json.loads((tmp_path / f"answers-{STAMP}.json").read_bytes()) == run
    stats = answers.audit(run, CASES, sources, info)[0]["summary"]["dense"]
    assert stats["failed_calls"] == 15 and stats["calls_with_usage"] == 0
    assert stats["abstained"] == {"mean": 0, "n": 3}
    assert stats["refused"] == {"mean": 1, "n": 3}
    assert "correct" not in stats
