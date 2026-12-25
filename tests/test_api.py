"""Exercise the ASGI boundary, real queues and persistence without live calls."""
from datetime import timedelta
from threading import Event
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from filing_analyst.api import services
from filing_analyst.api.main import create_app
from filing_analyst.api.schemas import Run
from filing_analyst.graph import workflow
from filing_analyst.graph.routing import Decision
from filing_analyst.ingestion.manifest import resolve
from filing_analyst.llm.gateway import GatewayError, Usage
from filing_analyst.observability import request_trace
from filing_analyst.rag.ask import Claim, FilingAnswer
from filing_analyst.research import approval
from filing_analyst.research.approval import Approvals

PLAN = {"issuer": "MSFT", "topic": "competition"}
PAIR = {"ticker": "MSFT", "start": 2025, "end": 2026}
A = {"X-API-Key": "first"}
B = {"X-API-Key": "second"}


@pytest.fixture
def app(tmp_path):
    return create_app(root=tmp_path, keys=["first", "second"], capacity=1)


@pytest.fixture
def client(app):
    with TestClient(app, headers=A) as session:
        yield session


def test_health_docs_and_auth(app):
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert client.get("/docs").status_code == 200
        assert "/ask" in client.get("/openapi.json").json()["paths"]
        assert client.get("/filings").status_code == 401
        assert client.get("/filings", headers={"X-API-Key": "wrong"}).status_code == 401
        filings = client.get("/filings", headers=A).json()
        assert len(filings) == 4
        assert all(f["item"] == "1A" and f["url"].startswith("https://www.sec.gov/") for f in filings)


def test_filing_counts_are_optional_and_tolerate_missing_sources(client, monkeypatch):
    source = Mock(side_effect=[{"passages": [1, 2, 3], "tree": {"topics": [{"risks": [1, 2]}]}},
                               FileNotFoundError(), KeyError(), ValueError()])
    monkeypatch.setattr("filing_analyst.api.main.read_source", source)
    assert all(f["risk_count"] is None for f in client.get("/filings").json())
    source.assert_not_called()
    first, *others = client.get("/filings?stats=true").json()
    assert (first["risk_count"], first["passage_count"]) == (2, 3)
    assert all(f["risk_count"] is None and f["passage_count"] is None for f in others)


def test_run_list_scopes_and_summarizes_reviews(client):
    pending = client.post("/research", json=PLAN).json()
    assert client.get("/runs", headers=B).json() == []
    assert client.get("/runs").json() == [{
        "kind": "research", "status": "pending", "run_id": pending["run_id"],
        "subject": "Microsoft competition",
    }]


def test_expired_review_cannot_dispatch_from_run_history(client, app, tmp_path, monkeypatch):
    factory = Mock(side_effect=AssertionError("An expired plan must not create clients"))
    app.state.services.approvals = lambda owner: Approvals(
        owner, root=tmp_path / "research", runner_factory=factory)
    past = approval.now() - approval.TTL - timedelta(seconds=1)
    with monkeypatch.context() as clock:
        clock.setattr(approval, "now", lambda: past)
        pending = client.post("/research", json=PLAN).json()
    uid = pending["run_id"]
    assert client.get("/runs").json()[0]["status"] == "expired"
    assert client.get("/runs/" + uid).json()["review"] is None
    command = {"decision": "approve", "approval_digest": pending["review"]["approval_digest"]}
    assert client.post(f"/research/{uid}/approve", json=command).status_code == 409
    factory.assert_not_called()


def test_run_list_caps_results_in_creation_order(tmp_path):
    app = create_app(root=tmp_path, keys=[])
    with TestClient(app) as client:
        ids = [str(uuid4()) for _ in range(22)]
        for uid in ids:
            app.state.jobs.write("local", Run(run_id=uid, kind="comparison", status="partial",
                report={"ticker": "GOOG", "old_period": "2024-12-31", "new_period": "2025-12-31"}))
        rows = client.get("/runs").json()
        assert [r["run_id"] for r in rows] == ids[::-1][:20]
        assert rows[0]["subject"] == "GOOG FY2024–2025"
        assert "report" not in rows[0]


def test_readiness_offline(client, monkeypatch):
    monkeypatch.setattr(services.Settings, "from_env", Mock(return_value=None))
    monkeypatch.setattr(services, "read_source", lambda _: {})
    monkeypatch.setattr(services, "check_index", lambda _: None)
    assert client.get("/ready").json()["ready"]
    monkeypatch.setattr(services, "check_index", Mock(side_effect=OSError("private-path")))
    resp = client.get("/ready")
    assert resp.status_code == 503 and "private" not in resp.text


def test_api_rejects_remote_clients_in_local_mode(tmp_path):
    with TestClient(create_app(root=tmp_path, keys=[]), client=("192.0.2.1", 8000)) as client:
        assert client.get("/filings").status_code == 403


def test_provider_error_is_sanitized(client, app):
    gateway = Mock()
    gateway.structured.side_effect = GatewayError("private provider response")
    app.state.services.gateway = gateway
    result = client.post("/ask", json={"question": "What risks did MSFT report in FY2026?"})
    assert result.status_code == 503 and "private" not in result.text


def test_evidence_scoped_to_manifest(client, monkeypatch):
    item = resolve("MSFT", 2026)
    cid = item.accession + ":v1:1A:0001"
    monkeypatch.setattr(services, "read_source", lambda f: {
        "passages": [{"id": f.accession + ":v1:1A:0001", "start": 1, "end": 5,
                      "text": "risk", "section_path": ["AI"]}], "section_url": f.download_url})
    assert client.get("/evidence/" + cid).json()["excerpt"] == "risk"
    assert client.get("/evidence/" + cid + "9").status_code == 404
    assert client.get("/evidence/unknown").status_code == 404


@pytest.mark.parametrize("path,payload", [
    ("/compare-years", {**PAIR, "end": 2024}),
    ("/compare-years", {**PAIR, "start": 2024}),
    ("/compare-years", {**PAIR, "limit": 11}),
    ("/research", {**PLAN, "private-field": "private-value"}),
    ("/ask", {"question": "private-question", "thread_id": "private@email.invalid"}),
    ("/ask", {"question": "GOOG risks?", "scopes": [{"ticker": "MSFT", "year": 2025}]}),
])
def test_invalid_input_does_not_echo_values(client, path, payload):
    response = client.post(path, json=payload)
    assert response.status_code == 422
    assert "private" not in response.text


def test_block_and_clarify_without_gateway(client, app):
    gateway = Mock()
    app.state.services.gateway = gateway
    blocked = client.post("/ask", json={"question": "Should I buy MSFT?"})
    assert blocked.json()["answers"][0]["status"] == "blocked"
    missing = client.post("/ask", json={"question": "What are the risks?"})
    assert missing.json()["answers"][0]["status"] == "clarification"
    redirect = client.post("/ask", json={"question": "Compare Microsoft FY2025 and FY2026"})
    assert "/compare-years" in redirect.json()["answers"][0]["message"]
    assert not gateway.mock_calls


def test_peer_answers_and_owner_isolation(app, client, monkeypatch):
    text = "AI services may fail."
    usage = Usage("mock", 1, False, 1, 2, 3)
    route = Decision(route="dense", query="AI risks?", reason="Topic search")
    answer = FilingAnswer(claims=[Claim(statement=text, source="E1")])
    gateway = Mock()
    app.state.services.gateway = gateway
    gateway.structured.side_effect = [(route, usage), (answer, usage)] * 4

    def source(f):
        return {"filing": {"accession": f.accession}, "section_url": f.download_url,
                "passages": [{"id": f.accession + ":v1:1A:0001", "text": text,
                              "start": 0, "end": len(text)}]}

    def search(args):
        item = resolve(args["ticker"], args["year"])
        return {"navigation": None, "hits": [{"score": 1, "text": text, "metadata": {
            "accession": item.accession, "citation_id": item.accession + ":v1:1A:0001",
            "start": 0, "end": len(text)}}]}

    tool = Mock()
    tool.invoke.side_effect = search
    monkeypatch.setattr(workflow, "read_source", source)
    monkeypatch.setattr(workflow, "make_tools", lambda _: {"dense": tool})
    scopes = [{"ticker": name, "year": 2025} for name in ("MSFT", "GOOG")]
    request = {"question": "AI risks?", "scopes": scopes, "thread_id": "demo"}
    peers = client.post("/ask", json=request).json()["answers"]
    assert [a["ticker"] for a in peers] == ["MSFT", "GOOG"]
    assert peers[0]["claims"][0]["citation_id"] != peers[1]["claims"][0]["citation_id"]
    request["scopes"] = scopes[:1]
    assert client.post("/ask", json=request).json()["answers"][0]["status"] == "answered"
    followup = {"thread_id": "demo", "question": "What else?"}
    assert client.post("/ask", json=followup, headers=B).json()["answers"][0]["status"] == "clarification"
    assert client.post("/ask", json=followup).json()["answers"][0]["status"] == "answered"


def test_research_reject_replay_and_isolation(client):
    pending = client.post("/research", json=PLAN)
    assert pending.status_code == 201
    req = pending.json()
    run = "/runs/" + req["run_id"]
    url = "/research/" + req["run_id"] + "/approve"
    command = {"decision": "reject", "approval_digest": req["review"]["approval_digest"]}
    for suffix in ("", "/events", "/report"):
        assert client.get(run + suffix, headers=B).status_code == 404
    assert client.post(url, headers=B, json=command).status_code == 404
    assert client.post(url, json={**command, "approval_digest": "0"*64}).status_code == 409
    assert client.post(url, json=command).json()["status"] == "rejected"
    assert client.post(url, json=command).status_code == 409
    assert client.get(run+"/report").status_code == 409


def test_approved_run_and_download_across_restart(tmp_path):
    def fake(plan):
        with request_trace("test") as trace:
            return {"scope": plan.scope(), "plan_hash": plan.digest, "trace_id": trace.root["id"],
                    "notice": "Research demo", "rows": [], "usage": {}, "status": "partial"}
    runner = Mock(side_effect=fake)
    with TestClient(create_app(root=tmp_path, keys=[])) as client:
        req = client.post("/research", json=PLAN).json()
    app = create_app(root=tmp_path, keys=[])
    app.state.services.approvals = lambda owner: Approvals(
        owner, root=tmp_path / "research", runner_factory=lambda: runner)
    run = "/runs/" + req["run_id"]
    url = "/research/" + req["run_id"] + "/approve"
    command = {"decision": "approve", "approval_digest": req["review"]["approval_digest"]}
    with TestClient(app) as client:
        assert client.post(url, json=command).status_code == 202
        assert client.post(url, json=command).status_code == 409
        stream = client.get(run + "/events")
        assert "text/event-stream" in stream.headers["content-type"]
        assert [s for s in stream.text.splitlines() if s.startswith("data:")] == [
            "data: pending", "data: queued", "data: running", "data: partial"]
        assert "Research demo" not in stream.text
        assert client.get(run+"/events", headers={"Last-Event-ID": "4"}).text == ""
    with TestClient(create_app(root=tmp_path, keys=[])) as client:
        assert client.get(run).json()["status"] == "partial"
        assert "Research demo" in client.get(run+"/report").text
        assert client.post(url, json=command).status_code == 409
    runner.assert_called_once()


def test_missing_config_keeps_approval_pending(client, app, tmp_path):
    factory = Mock(side_effect=ValueError("secret missing"))
    app.state.services.approvals = lambda owner: Approvals(
        owner, root=tmp_path / "research", runner_factory=factory)
    req = client.post("/research", json=PLAN).json()
    url = "/research/" + req["run_id"] + "/approve"
    command = {"decision": "approve", "approval_digest": req["review"]["approval_digest"]}
    response = client.post(url, json=command)
    assert response.status_code == 503 and "secret" not in response.text
    assert client.get("/runs/" + req["run_id"]).json()["status"] == "pending"
    assert client.post(url, json={**command, "decision": "reject"}).status_code == 200


def test_capacity_and_safe_background_failure(client, app):
    release = Event()
    def busy(*args):
        release.wait(5)
        raise RuntimeError("secret traceback")
    app.state.services.compare = busy
    queued = client.post("/compare-years", json=PAIR)
    assert queued.status_code == 202
    try:
        assert client.post("/compare-years", json=PAIR).status_code == 429
    finally:
        release.set()
    path = "/runs/" + queued.json()["run_id"]
    assert "data: failed" in client.get(path+"/events").text
    result = client.get(path)
    assert result.json()["status"] == "failed" and "secret" not in result.text


def test_lost_comparison_is_not_replayed(tmp_path):
    run = Run(run_id=str(uuid4()), kind="comparison", status="running")
    app = create_app(root=tmp_path, keys=[])
    with TestClient(app):
        app.state.jobs.write("local", run)
    with TestClient(create_app(root=tmp_path, keys=[])) as client:
        assert client.get("/runs/" + run.run_id).json()["status"] == "interrupted"
