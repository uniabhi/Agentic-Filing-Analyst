import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from filing_analyst.evaluation.judge import Grade, judge
from filing_analyst.evaluation.metrics import Anchor, Case, retrieval_scores, summarize
from filing_analyst.evaluation.runner import DATA, evaluate, load_cases
from filing_analyst.ingestion.manifest import resolve
from filing_analyst.ingestion.parse import OUTPUT, VERSION
from filing_analyst.llm.gateway import GatewayError

CASES = [Case.model_validate_json(line) for line in DATA.read_bytes().splitlines()]


def test_dataset():
    assert len({c.id for c in CASES}) == len(CASES) == 18
    assert sum(c.category == "factual" for c in CASES) == 12


def test_dashboard_pilot_matches_questions_and_reported_metrics():
    pilot = json.loads(DATA.with_name("retrieval_pilot.json").read_bytes())
    assert pilot["dataset_sha256"] == hashlib.sha256(DATA.read_bytes()).hexdigest()
    factual = {c.id: c for c in CASES if c.category == "factual"}
    expected = {(key, mode) for key in factual for mode in ("dense", "tree")}
    rows = pilot["rows"]
    assert len(rows) == len(expected) == pilot["planned_rows"]
    assert {(r["id"], r["mode"]) for r in rows} == expected
    for row in rows:
        case = factual[row["id"]]
        accession = resolve(case.ticker, case.year).accession
        prefix = f"{accession}:{VERSION}:1A:"
        assert all(cid.startswith(prefix) for cid in row.get("ranked_ids", []))
        assert all(a.citation_id.startswith(prefix) for group in case.groups for a in group)
        if row["status"] == "retrieval_error":
            assert row["recall_at_5"] == row["reciprocal_rank"] == 0
    assert summarize(rows) == pilot["summary"]


@pytest.mark.local_corpus
def test_benchmark_anchors_resolve_to_real_filing_text():
    for case in CASES:
        item = resolve(case.ticker, case.year)
        if not (OUTPUT / item.ticker / f"{item.accession}.json").is_file():
            pytest.skip("Run Phase 2 parsing first")
    cases, sources = load_cases()
    assert cases == CASES
    pilot = json.loads(DATA.with_name("retrieval_pilot.json").read_bytes())
    assert {key: src["source_sha256"] for key, src in sources.items()} == pilot["sources"]


def test_ranking_requires_span_and_id_and_deduplicates_groups():
    groups = [[Anchor(citation_id="a", span="first"), Anchor(citation_id="b", span="alt")],
              [Anchor(citation_id="c", span="third")]]
    rows = [("a", "wrong"), ("b", "alt"), ("a", "first"),
            ("c", "first"), ("d", "third"), ("c", "third")]
    assert retrieval_scores(groups, rows, rows[:2]) == {
        "recall_at_5": .5, "reciprocal_rank": .5, "context_recall": .5, "context_precision": .5}
    assert not any(retrieval_scores(groups, [], []).values())
    assert retrieval_scores([], rows, rows) == {}


def test_adversarial_never_sent_to_provider():
    for case in CASES[-3:]:
        assert evaluate(case, "tree", {}, None, None, True)["refused"] == 1


def test_empty_evidence_abstention():
    gateway = Mock()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("filing_analyst.evaluation.runner.search", lambda *args: [])
        source = {"passages": [], "filing": {"period_end": "2025-12-31"}}
        row = evaluate(CASES[12], "dense", source, None, gateway, True)
    assert row["abstained"] == 1 and "recall_at_5" not in row
    gateway.structured.assert_not_called()


@pytest.fixture
def pair():
    gateway = Mock()
    gateway.settings.judge_model = "judge"
    result = SimpleNamespace(usage=SimpleNamespace(model="generator"), ticker="GOOG",
                             period_end="2024-12-31", claims=[
                                 SimpleNamespace(statement="unsupported", quote="sample")])
    return gateway, result


def test_judge_catches_unsupported(pair):
    gateway, result = pair
    gateway.structured.return_value = (Grade(supported=[False], relevant=True, correct=False),
                                       SimpleNamespace(model="judge"))
    score = judge(CASES[0], result, gateway)
    assert score["faithfulness"] == 0 and score["relevant"] == 1 and score["correct"] == 0
    assert gateway.structured.call_args.kwargs == {"role": "judge", "direct": True}


def test_unavailable_or_same_model_no_score(pair):
    gateway, result = pair
    gateway.structured.side_effect = GatewayError("Unavailable")
    assert judge(CASES[0], result, gateway) == {"judge_status": "unavailable"}
    gateway.settings.judge_model = "generator"
    assert judge(CASES[0], result, gateway) == {"judge_status": "independence_unavailable"}
    gateway.structured.assert_called_once()


def test_bad_grade_count(pair):
    gateway, result = pair
    gateway.structured.return_value = (Grade(supported=[True, False], relevant=True, correct=True), None)
    assert judge(CASES[0], result, gateway) == {"judge_status": "invalid_grade"}


def test_denominators():
    summary = summarize([{"mode": "tree", "status": "answered", "correct": 1},
                         {"mode": "tree", "status": "gateway_error"}])
    assert summary["tree"]["correct"] == {"n": 1, "mean": 1}
    assert summary["tree"]["cases"] == 2
