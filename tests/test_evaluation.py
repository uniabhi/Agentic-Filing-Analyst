from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from filing_analyst.evaluation.judge import Grade, judge
from filing_analyst.evaluation.metrics import Anchor, Case, retrieval_scores, summarize
from filing_analyst.evaluation.runner import DATA, evaluate
from filing_analyst.llm.gateway import GatewayError

CASES = [Case.model_validate_json(line) for line in DATA.read_bytes().splitlines()]


def test_dataset():
    assert len({c.id for c in CASES}) == len(CASES) == 18
    assert sum(c.category == "factual" for c in CASES) == 12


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
