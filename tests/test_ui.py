"""Exercise Streamlit against a temporary FastAPI backend, without live providers."""
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from filing_analyst.api.main import create_app
from filing_analyst.api.schemas import Run
from filing_analyst.config import PROJECT_ROOT
from filing_analyst.ui.client import safe_link

APP = PROJECT_ROOT / "src" / "filing_analyst" / "ui" / "app.py"


@pytest.fixture
def dashboard(tmp_path, monkeypatch):
    app = create_app(root=tmp_path, keys=[])
    app.state.services.gateway = Mock()
    calls = []
    monkeypatch.setenv("FILING_API_URL", "http://testserver")
    monkeypatch.setattr("filing_analyst.api.main.read_source", Mock(side_effect=FileNotFoundError))
    with TestClient(app) as client:
        def send(method, url, *, headers, json, **kwargs):
            assert url.startswith("http://testserver/")
            path = url.removeprefix("http://testserver")
            calls.append((path, json, headers))
            if path.endswith("/approve"):
                assert json["decision"] == "reject"
            return client.request(method, path, headers=headers, json=json)

        monkeypatch.setattr(httpx, "request", send)
        ui = AppTest.from_file(str(APP), default_timeout=15).run()
        assert not ui.exception and not ui.error
        yield ui, calls, app.state.services


def click(ui, name):
    next(b for b in ui.button if b.label == name).click().run()
    assert not ui.exception and not ui.error


def test_research_review_reopen_and_reject(dashboard):
    ui, calls, _ = dashboard
    click(ui, "Research")
    click(ui, "Create review plan")
    uid = ui.session_state.detail_id
    assert ui.button(key="yes"+uid).disabled
    ui.checkbox[0].check().run()
    assert not ui.button(key="yes"+uid).disabled
    assert [path for path, body, _ in calls if body] == ["/research"]
    click(ui, "All runs")
    click(ui, "Open")
    assert ui.button(key="yes"+uid).disabled
    click(ui, "Reject plan")
    assert "rejected" in ui.info[0].value
    assert [path for path, body, _ in calls if body] == ["/research", f"/research/{uid}/approve"]


def test_question_guardrail_and_account_change(dashboard):
    ui, calls, services = dashboard
    click(ui, "Ask a question")
    ui.text_area[0].set_value("Should I buy MSFT?")
    click(ui, "Ask filings")
    assert ui.text[0].value == "Request withheld"
    assert not services.gateway.mock_calls
    assert ui.session_state.conversations
    ui.text_input(key="client_key").set_value("test-client").run()
    assert not ui.exception
    assert "conversations" not in ui.session_state
    assert calls[-1][2] == {"X-API-Key": "test-client"}


def test_comparison_defaults_and_download(dashboard, monkeypatch):
    ui, calls, services = dashboard
    ref = {"citation_id": "example:v1:1A:0001", "quote": "Sample heading",
           "url": "https://www.sec.gov/filing"}
    report = {"ticker": "MSFT", "old_period": "2025-06-30", "new_period": "2026-06-30",
              "old_risks": 1, "new_risks": 1, "pairs_scored": 1, "offline": True,
              "counts": {"pending": 1}, "notice": "Offline example",
              "rows": [{"old": [ref], "new": [ref], "alignment": "pair",
                        "status": "pending", "reason": "offline"}]}
    services.compare = lambda uid, body: Run(run_id=uid, kind="comparison", status="partial", report=report)
    monkeypatch.setattr("filing_analyst.api.main.evidence", lambda cid: {
        "citation_id": cid, "ticker": "MSFT", "period_end": "2025-06-30", "section_path": ["Risk"],
        "excerpt": "Full sample text", "start": 0, "end": 16, "url": ref["url"]})
    click(ui, "Compare years")
    click(ui, "Compare filings")
    ui.run()
    assert [body for path, body, _ in calls if path == "/compare-years"] == [
        {"ticker": "MSFT", "start": 2025, "end": 2026, "limit": 0, "focus": ""}]
    assert len(ui.get("download_button")) == 1
    assert len(ui.toggle) == 2
    ui.toggle[0].set_value(True).run()
    assert "Full sample text" in [t.value for t in ui.text]
    assert not ui.exception


def test_evaluation_available_without_server(monkeypatch):
    monkeypatch.setattr(httpx, "request", Mock(side_effect=httpx.ConnectError("private-error")))
    ui = AppTest.from_file(str(APP), default_timeout=15).run()
    assert "private-error" not in ui.error[0].value
    click(ui, "Evaluation")
    assert len(ui.dataframe[0].value) == 24
    assert len(ui.dataframe[1].value) == 2
    assert "Judge-supported claims" in ui.dataframe[2].value
    assert any(m.label == "Median retrieval" for m in ui.metric)


def test_external_links_are_limited_to_known_hosts():
    assert safe_link("https://www.sec.gov/Archives/example")
    assert not safe_link("https://www.sec.gov@other.example/")
    assert not safe_link("http://www.microsoft.com/")
    assert not safe_link("javascript:alert(0)")
