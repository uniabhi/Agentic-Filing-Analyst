"""Metadata-only spans. Never pass graph state, prompts or exception messages to the SDK."""
import json
import logging
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
from time import perf_counter
from uuid import uuid4

from dotenv import dotenv_values
from langsmith import Client, tracing_context

from filing_analyst.config import PROJECT_ROOT

LOG = logging.getLogger(__name__)
ROOT = PROJECT_ROOT / "data" / "runtime" / "traces"
_current = ContextVar("filing_span", default=None)
_METRICS = ("recall_at_5", "reciprocal_rank", "context_precision", "context_recall",
            "answered", "citation_recall", "abstained", "refused", "faithfulness",
            "relevant", "correct", "retrieval_ms")
_CID = re.compile(r"\d{10}-\d{2}-\d{6}:v\d+:1A:\d{4}")


def _new(name, kind, parent=None):
    uid = str(uuid4())
    now = datetime.now(timezone.utc)
    order = now.strftime("%Y%m%dT%H%M%S%fZ") + uid
    return dict(id=uid, name=name, run_type=kind, inputs={}, outputs={},
                start_time=now.isoformat(), trace_id=parent["trace_id"] if parent else uid,
                parent_run_id=parent["id"] if parent else None,
                dotted_order=parent["dotted_order"] + "." + order if parent else order)


def _end(run, start):
    run["end_time"] = datetime.now(timezone.utc).isoformat()
    run["outputs"]["latency_ms"] = round(1000 * (perf_counter() - start), 2)


class Trace:
    def __init__(self, name):
        self.root = _new(name, "chain")
        self.runs = [self.root]
        self.start = perf_counter()

    @contextmanager
    def active(self):
        token = _current.set((self, self.root))
        try:
            # Automatic LangChain tracing would serialize unfiltered graph inputs.
            with tracing_context(enabled=False):
                yield
        finally:
            _current.reset(token)

    def finish(self):
        _end(self.root, self.start)
        try:
            env = {**dotenv_values(PROJECT_ROOT / ".env"), **os.environ}
            mode = env.get("FILING_TRACE", "local")
            if mode == "off":
                return
            try:
                ROOT.mkdir(parents=True, exist_ok=True)
                (ROOT / f"{self.root['id']}.json").write_text(
                    json.dumps(self.runs, indent=2), encoding="utf8")
            except OSError:
                LOG.warning("Local trace write failed")
            if mode != "langsmith":
                return
            if not env.get("LANGSMITH_API_KEY"):
                LOG.warning("LangSmith key missing. Keeping local trace.")
                return
            client = Client(api_key=env["LANGSMITH_API_KEY"], timeout_ms=5000,
                            api_url=env.get("LANGSMITH_ENDPOINT") or None,
                            workspace_id=env.get("LANGSMITH_WORKSPACE_ID") or None,
                            tracing_error_callback=_export_error,
                            auto_batch_tracing=False, omit_traced_runtime_info=True)
            project = env.get("LANGSMITH_PROJECT") or "agentic-filing-analyst"
            client.batch_ingest_runs(create=[dict(run, session_name=project) for run in self.runs])
        except Exception:
            LOG.warning("Trace export failed. Analysis is unaffected.")


def _export_error(error):
    if "403" in str(error):
        LOG.warning("LangSmith returned HTTP 403. Check the workspace and key permissions.")
    else:
        LOG.warning("LangSmith export failed. Check the local trace.")


@contextmanager
def request_trace(name):
    if _current.get():
        yield _current.get()[0]
        return
    trace = Trace(name)
    try:
        with trace.active():
            yield trace
    except BaseException:
        trace.root["error"] = "request_failed"
        raise
    finally:
        trace.finish()


@contextmanager
def span(name, kind="chain"):
    current = _current.get()
    if not current:
        yield {}
        return
    trace, parent = current
    run = _new(name, kind, parent)
    trace.runs.append(run)
    token = _current.set((trace, run))
    started = perf_counter()
    try:
        yield run
    except BaseException:
        run.setdefault("error", "operation_failed")
        raise
    finally:
        _end(run, started)
        _current.reset(token)


def record(row):
    """Copy only application-controlled status, numeric metrics and SEC IDs."""
    current = _current.get()
    if not current:
        return
    trace, run = current
    out = run["outputs"]
    for key in ("route", "status", "judge_status", "mode", "blocked"):
        value = row.get(key)
        if isinstance(value, str) and re.fullmatch("[a-z_]{1,40}", value):
            out[key] = value
            trace.root["outputs"][key] = value
    for key in _METRICS:
        if type(row.get(key)) in (int, float):
            out[key] = row[key]
    ids = row.get("ranked_ids") or row.get("evidence_ids") or [
        e["citation_id"] for e in row.get("evidence", [])]
    if ids:
        out["source_ids"] = [cid for cid in ids if isinstance(cid, str) and _CID.fullmatch(cid)]
    if row.get("attempts"):
        out["retrieved"] = row["attempts"][-1]["retrieved"]


def node_span(name, node):
    @wraps(node)
    def wrapped(state):
        with span(name, "tool" if name in ("tree", "dense") else "chain"):
            if name == "prepare" and state.get("blocked"):
                record({"blocked": state["blocked"]})
            update = node(state)
            record(update)
            return update
    return wrapped


def traced(name):
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            with request_trace(name):
                result = fn(*args, **kwargs)
                if isinstance(result, dict):
                    record({"status": "partial" if result["partial"] else "compared"})
                else:
                    record(result.model_dump())
                return result
        return wrapped
    return decorate
