"""Graph-level tests using real checkpoints and no external providers."""

from unittest.mock import Mock

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from filing_analyst.graph import workflow
from filing_analyst.graph.routing import Decision
from filing_analyst.llm.gateway import GatewayError, Usage
from filing_analyst.rag.ask import Claim, FilingAnswer

A = {"configurable": {"thread_id": "A"}}
B = {"configurable": {"thread_id": "B"}}
QUESTION = "Microsoft FY2026: what are the AI risks?"
TEXT = "AI products can have errors."
USAGE = Usage("mock", 1, False, 1, 2, 3)
EMPTY = {"hits": [], "navigation": None}


def decision(mode="dense", query="What are the AI risks?"):
    return Decision(route=mode, query=query, reason="Test route"), USAGE


def reply(source="E1"):
    return FilingAnswer(claims=[Claim(statement=TEXT, source=source)]), USAGE


def payload(query, ticker, year):
    item = workflow.resolve(ticker, year)
    return {"hits": [{"text": TEXT, "score": 1.0, "metadata": {
        "accession": item.accession, "citation_id": item.accession + ":1",
        "start": 0, "end": len(TEXT),
    }}], "navigation": None}


@pytest.fixture
def setup(monkeypatch):
    def source(item):
        return {"filing": {"accession": item.accession}, "section_url": item.download_url,
                "passages": [{"id": item.accession + ":1", "text": TEXT,
                              "start": 0, "end": len(TEXT)}]}

    monkeypatch.setattr(workflow, "read_source", source)
    tools = {"dense": Mock(), "tree": Mock()}
    for tool in tools.values():
        tool.invoke.side_effect = lambda args: payload(**args)
    gateway = Mock()
    app = workflow.build_graph(gateway, InMemorySaver(), tools=tools)
    return app, gateway, tools


@pytest.mark.parametrize("mode", ["dense", "tree"])
def test_stream_and_route(setup, mode):
    app, gateway, tools = setup
    gateway.structured.side_effect = [decision(mode), reply()]
    updates = list(app.stream({"question": QUESTION}, A, stream_mode="updates"))
    assert [next(iter(step)) for step in updates] == [
        "prepare", "route", mode, "check_evidence", "generate", "finish"
    ]
    state = app.get_state(A).values
    assert state["result"]["claims"][0]["quote"] == TEXT
    assert state["evidence"] == [] and state["payload"] == {}
    assert state["router_usage"]["input_tokens"] == 2
    tools[mode].invoke.assert_called_once()


@pytest.mark.parametrize("question", ["MSFT 2024 risks?", "Compare FY2025 and FY2026",
                                     "Microsoft vs Alphabet", "", "x" * 1201])
def test_scope_before_model(setup, question):
    app, gateway, _ = setup
    state = app.invoke({"question": question}, A)
    assert state["status"] == "clarification"
    gateway.structured.assert_not_called()


def test_missing_period_then_reply(setup):
    app, gateway, _ = setup
    assert app.invoke({"question": "What risks does Alphabet face?"}, A)["status"] == "clarification"
    gateway.structured.side_effect = [decision(), reply()]
    state = app.invoke({"question": "2025"}, A)
    assert state["selected"] == {"ticker": "GOOG", "year": 2025}
    assert "What risks does Alphabet face?" in gateway.structured.call_args_list[0].args[0][1].content


def test_sqlite_reopen_and_isolation(setup, tmp_path):
    _, gateway, tools = setup
    gateway.structured.side_effect = [decision(), reply(), decision(), reply()]
    path = str(tmp_path / "threads.db")
    with SqliteSaver.from_conn_string(path) as saver:
        app = workflow.build_graph(gateway, saver, tools=tools)
        original = app.invoke({"question": QUESTION}, A)
    with SqliteSaver.from_conn_string(path) as saver:
        app = workflow.build_graph(gateway, saver, tools=tools)
        assert app.invoke({"question": "What about FY2025?"}, B)["status"] == "clarification"
        second = app.invoke({"question": "What about FY2025?"}, A)
        assert second["selected"] == {"ticker": "MSFT", "year": 2025}
        assert len(second["attempts"]) == 1
        assert second["result"]["evidence_ids"] != original["result"]["evidence_ids"]
        assert "What are the AI risks?" in gateway.structured.call_args_list[2].args[0][1].content
        switched = app.invoke({"question": "And Alphabet?"}, A)
        assert switched["status"] == "clarification"
        assert not switched["result"] and not switched["attempts"]


@pytest.mark.parametrize("first,second", [("dense", "tree"), ("tree", "dense")])
def test_alternate_once(setup, first, second):
    app, gateway, tools = setup
    tools[first].invoke.side_effect = None
    tools[first].invoke.return_value = EMPTY
    gateway.structured.side_effect = [decision(first), reply()]
    state = app.invoke({"question": QUESTION}, A)
    assert [a["mode"] for a in state["attempts"]] == [first, second]
    assert state["status"] == "answered"


def test_both_abstain(setup):
    app, gateway, _ = setup
    gateway.structured.side_effect = [decision(), (FilingAnswer(claims=[]), USAGE),
                                      (FilingAnswer(claims=[]), USAGE)]
    state = app.invoke({"question": QUESTION}, A)
    assert state["status"] == "insufficient_evidence" and len(state["attempts"]) == 2


def test_scope_change_rejected(setup):
    app, gateway, tools = setup
    gateway.structured.return_value = decision("dense", "Alphabet FY2025 risks?")
    assert app.invoke({"question": QUESTION}, A)["status"] == "clarification"
    tools["dense"].invoke.assert_not_called()


def test_cross_filing_hit_is_rejected(setup):
    app, gateway, tools = setup
    tools["dense"].invoke.side_effect = lambda args: payload("q", "GOOG", 2025)
    gateway.structured.return_value = decision()
    assert app.invoke({"question": QUESTION}, A)["status"] == "data_error"
    gateway.structured.assert_called_once()


def test_no_retry_invalid_citation(setup):
    app, gateway, tools = setup
    gateway.structured.side_effect = [decision(), reply("E999")]
    assert app.invoke({"question": QUESTION}, A)["status"] == "invalid_citation"
    tools["tree"].invoke.assert_not_called()


def test_failed_route_clears_last_answer(setup):
    app, gateway, _ = setup
    gateway.structured.side_effect = [decision(), reply(), GatewayError("Unavailable")]
    app.invoke({"question": QUESTION}, A)
    failed = app.invoke({"question": "More details?"}, A)
    assert failed["status"] == "gateway_error"
    assert not failed["result"] and not failed["attempts"]


def test_explicit_item_uses_tree(setup):
    app, gateway, tools = setup
    gateway.structured.side_effect = [decision("dense"), reply()]
    state = app.invoke({"question": "Microsoft FY2026 Item 1A: AI risks?"}, A)
    assert state["result"]["mode"] == "tree"
    tools["dense"].invoke.assert_not_called()


def test_new_request_supersedes_pending(setup):
    app, gateway, _ = setup
    app.invoke({"question": "Microsoft risks?"}, A)
    gateway.structured.side_effect = [decision(), reply()]
    state = app.invoke({"question": "Alphabet FY2025 AI risks?"}, A)
    assert state["selected"]["ticker"] == "GOOG"
    assert "Microsoft" not in gateway.structured.call_args_list[0].args[0][1].content


def test_relative_date_is_not_silently_inherited(setup):
    app, gateway, _ = setup
    gateway.structured.side_effect = [decision(), reply()]
    app.invoke({"question": QUESTION}, A)
    assert app.invoke({"question": "And last year?"}, A)["status"] == "clarification"


def test_tool_failure_does_not_trigger_another_tool(setup):
    app, gateway, tools = setup
    gateway.structured.return_value = decision("tree")
    tools["tree"].invoke.side_effect = GatewayError("Unavailable")
    assert app.invoke({"question": QUESTION}, A)["status"] == "gateway_error"
    tools["dense"].invoke.assert_not_called()
