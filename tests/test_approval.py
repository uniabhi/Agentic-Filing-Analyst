"""Real SQLite checkpoints and LangGraph interrupts, without hosted providers."""
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest

from filing_analyst.observability import request_trace
from filing_analyst.research import approval
from filing_analyst.research.approval import ApprovalError, Approvals
from filing_analyst.research.plan import Plan

PLAN = Plan(issuer="MSFT", topic="ai-infrastructure", as_of="2026-10-01")


def report(plan):
    with request_trace("test") as trace:
        return {"scope": plan.scope(), "plan_hash": plan.digest, "trace_id": trace.root["id"],
                "notice": "Only in the saved report", "rows": [], "usage": {}, "status": "partial"}


def service(root, run=report, owner="alice"):
    return Approvals(owner, root=root, runner_factory=lambda: run)


def decide(store, request, action="approve"):
    return store.decide(request["request_id"], request["approval_digest"], action)


def test_approval_after_restart_and_no_replay(tmp_path):
    runner = Mock(side_effect=report)
    request = service(tmp_path).submit(PLAN)
    assert service(tmp_path).status(request["request_id"]) == request
    assert "owner" not in request
    result = decide(service(tmp_path, runner), request)
    assert result["status"] == "partial" and Path(result["brief"]).exists()
    assert service(tmp_path).status(request["request_id"]) == result
    assert "approval_digest" not in result
    for action in ("approve", "reject"):
        with pytest.raises(ApprovalError, match="already decided"):
            decide(service(tmp_path, runner), request, action)
    runner.assert_called_once_with(PLAN)
    saved = json.loads(Path(result["brief"]).with_suffix(".json").read_bytes())
    assert saved["request_id"] == request["request_id"]
    db = (tmp_path / "approvals.sqlite").read_bytes()
    assert b"Only in the saved report" not in db and b"alice" not in db


def test_rejection_does_not_construct_clients(tmp_path):
    factory = Mock()
    store = Approvals("owner", root=tmp_path, runner_factory=factory)
    request = store.submit(PLAN)
    assert decide(store, request, "reject")["status"] == "rejected"
    with pytest.raises(ApprovalError):
        decide(store, request)
    factory.assert_not_called()
    assert not list(tmp_path.glob("*.md"))


def test_recent_shows_only_latest_state_for_owner(tmp_path):
    store = service(tmp_path)
    assert store.recent() == []
    a = store.submit(PLAN)
    b = store.submit(PLAN)
    service(tmp_path, owner="bob").submit(PLAN)
    decide(store, a, "reject")
    rows = service(tmp_path).recent()
    assert len(rows) == 2
    assert {r["request_id"]: r["status"] for r in rows} == {
        a["request_id"]: "rejected", b["request_id"]: "pending"}
    assert "approval_digest" not in rows[0]


def test_digest_bound_to_review_and_owner(tmp_path):
    runner = Mock()
    store = service(tmp_path, runner)
    a, b = store.submit(PLAN), store.submit(PLAN)
    assert a["approval_digest"] != b["approval_digest"]
    with pytest.raises(ApprovalError):
        store.decide(a["request_id"], b["approval_digest"], "approve")
    other = service(tmp_path, runner, owner="bob")
    with pytest.raises(ApprovalError):
        other.status(a["request_id"])
    with pytest.raises(ApprovalError):
        decide(other, a)
    with pytest.raises(ApprovalError):
        decide(store, a, "yes")
    with pytest.raises(ApprovalError):
        store.status("../outside")
    runner.assert_not_called()


def test_expiry_is_enforced_on_reopen(tmp_path, monkeypatch):
    runner = Mock()
    start = approval.now()
    monkeypatch.setattr(approval, "now", lambda: start)
    request = service(tmp_path).submit(PLAN)
    monkeypatch.setattr(approval, "now", lambda: start + timedelta(minutes=30))
    store = service(tmp_path, runner)
    expired = store.status(request["request_id"])
    assert expired["status"] == "expired" and "approval_digest" not in expired
    with pytest.raises(ApprovalError, match="expired"):
        decide(store, request)
    runner.assert_not_called()


def test_changed_scope_rejected(tmp_path, monkeypatch):
    factory = Mock()
    store = Approvals("owner", root=tmp_path, runner_factory=factory)
    request = store.submit(PLAN)
    monkeypatch.setattr(Plan, "scope", lambda self: {"max_searches": 50})
    with pytest.raises(ApprovalError, match="match"):
        decide(store, request)
    factory.assert_not_called()


def test_configuration_error_preserves_pending_request(tmp_path):
    store = Approvals("alice", root=tmp_path, runner_factory=Mock(side_effect=ValueError("missing")))
    request = store.submit(PLAN)
    with pytest.raises(ValueError, match="missing"):
        decide(store, request)
    assert store.status(request["request_id"]) == request


def test_concurrent_approval_runs_only_once(tmp_path):
    started, release = Event(), Event()
    def hold(plan):
        started.set()
        assert release.wait(10)
        return report(plan)
    runner = Mock(side_effect=hold)
    store = service(tmp_path, runner)
    request = store.submit(PLAN)
    with ThreadPoolExecutor(max_workers=1) as pool:
        executing = pool.submit(decide, store, request)
        try:
            assert started.wait(10)
            with pytest.raises(ApprovalError, match="busy"):
                decide(service(tmp_path, runner), request)
        finally:
            release.set()
        assert executing.result()["status"] == "partial"
    runner.assert_called_once()


def test_provider_failure_consumes_approval_without_error_body(tmp_path):
    runner = Mock(side_effect=RuntimeError("private-provider-error"))
    store = service(tmp_path, runner)
    request = store.submit(PLAN)
    assert decide(store, request)["status"] == "failed"
    with pytest.raises(ApprovalError):
        decide(store, request)
    assert b"private-provider-error" not in (tmp_path / "approvals.sqlite").read_bytes()
    runner.assert_called_once()


@pytest.mark.parametrize("json_written", [True, False])
def test_crash_recovery_cannot_repeat_live_work(tmp_path, monkeypatch, json_written):
    runner = Mock(side_effect=report)
    store = service(tmp_path, runner)
    request = store.submit(PLAN)

    def crash(data, root):
        if json_written:
            (root / (data["trace_id"] + ".json")).write_text(json.dumps(data), encoding="utf8")
        raise SystemExit("simulated process termination")

    with monkeypatch.context() as patch:
        patch.setattr(approval, "save", crash)
        with pytest.raises(SystemExit):
            decide(store, request)
    reopened = service(tmp_path, runner)
    result = reopened.status(request["request_id"])
    assert result["status"] == ("partial" if json_written else "interrupted")
    if json_written:
        assert Path(result["brief"]).exists()
    assert reopened.status(request["request_id"]) == result
    with pytest.raises(ApprovalError):
        decide(reopened, request)
    runner.assert_called_once()
