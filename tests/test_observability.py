import json
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from filing_analyst import observability as obs
from filing_analyst.graph.workflow import build_graph
from filing_analyst.llm.gateway import Gateway
from filing_analyst.llm.settings import Settings


@pytest.fixture
def local(tmp_path, monkeypatch, offline_tracing):
    monkeypatch.setattr(obs, "ROOT", tmp_path)
    monkeypatch.setattr(obs, "dotenv_values", lambda path: {})
    monkeypatch.setenv("FILING_TRACE", "local")
    return tmp_path


@pytest.mark.parametrize("stream", [True, False])
def test_private_graph_trace(local, stream):
    config = {"configurable": {"thread_id": "private-thread"}}
    app = build_graph(None, InMemorySaver())
    turn = {"question": "Contact private-marker@example.invalid"}
    if stream:
        list(app.stream(turn, config, stream_mode="updates"))
    else:
        app.invoke(turn, config)
    path, = local.glob("*.json")
    data = path.read_text()
    assert "private" not in data
    root, prepare, clarify = json.loads(data)
    assert root["outputs"]["status"] == "blocked"
    assert root["outputs"]["blocked"] == "sensitive"
    assert prepare["parent_run_id"] == clarify["trace_id"] == root["id"] == path.stem
    assert obs._current.get() is None


def test_fallback_and_tokens(local, monkeypatch):
    settings = Settings(groq_key="unused", gemini_key="unused")
    first, second = Mock(), Mock()
    first.invoke.side_effect = TimeoutError("private-error")
    second.invoke.return_value = AIMessage(content="private-answer", usage_metadata={
        "input_tokens": 8, "output_tokens": 5, "total_tokens": 13})
    monkeypatch.setattr("filing_analyst.llm.gateway.time.sleep", lambda _: None)
    gateway = Gateway(settings, clients={settings.generator_model: first,
                                         settings.fallback_model: second})
    with obs.request_trace("test") as trace:
        with obs.span("generate"):
            gateway.invoke([HumanMessage(content="private-query")])
    assert "private" not in json.dumps(trace.runs)
    root, node, attempt, retry, fallback = trace.runs
    assert attempt["error"] == retry["error"] == "transient"
    assert fallback["parent_run_id"] == node["id"]
    assert fallback["extra"]["metadata"]["fallback"]
    assert fallback["outputs"]["usage_metadata"]["total_tokens"] == 13


def test_cloud_metadata_and_failure(local, monkeypatch, caplog):
    client = Mock()
    monkeypatch.setattr(obs, "Client", client)
    monkeypatch.setenv("FILING_TRACE", "langsmith")
    monkeypatch.setenv("LANGSMITH_API_KEY", "private-key")
    client.return_value.batch_ingest_runs.side_effect = RuntimeError("private-error")
    with obs.request_trace("filing.evaluation") as trace:
        obs.record({"mode": "tree", "reciprocal_rank": .5, "question": "private-query",
                    "ranked_ids": ["private-id", "0001652044-25-000014:v1:1A:0040"]})
    run, = client.return_value.batch_ingest_runs.call_args.kwargs["create"]
    assert run["outputs"]["reciprocal_rank"] == .5
    assert len(run["outputs"]["source_ids"]) == 1
    assert (local / (trace.root["id"] + ".json")).exists()
    client.call_args.kwargs["tracing_error_callback"](ValueError("403 private-error"))
    assert "403" in caplog.text and "private" not in caplog.text + json.dumps(run)


def test_stream_close_restores_context(local):
    stream = build_graph(None).stream({"question": "MSFT"}, stream_mode="updates")
    next(stream)
    assert obs._current.get() is None
    stream.close()
    assert len(list(local.glob("*.json"))) == 1


def test_off_skips_both_sinks(local, monkeypatch):
    monkeypatch.setenv("FILING_TRACE", "off")
    client = Mock()
    monkeypatch.setattr(obs, "Client", client)
    with obs.request_trace("test"):
        pass
    assert not list(local.iterdir())
    client.assert_not_called()
