"""Durable single-machine research approvals. One SQLite thread per request."""
import hashlib
import json
import os
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import TypedDict
from uuid import UUID, uuid4

from dotenv import dotenv_values
from filelock import FileLock, Timeout
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from langsmith import tracing_context

from filing_analyst.config import PROJECT_ROOT
from filing_analyst.observability import record, request_trace, span
from .plan import Plan
from .report import ROOT, save

TTL = timedelta(minutes=30)


class ApprovalError(ValueError):
    """Invalid, unavailable or already consumed approval."""


class State(TypedDict, total=False):
    request_id: str
    owner: str
    plan: dict
    scope: dict
    expires_at: str
    status: str
    trace_id: str
    decided_at: str
    brief: str
    usage: dict


def now():
    return datetime.now(timezone.utc)


def _digest(state):
    fields = {k: state[k] for k in ("request_id", "owner", "plan", "scope", "expires_at")}
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def _view(state):
    view = {k: v for k, v in state.items() if k not in ("owner", "plan")}
    if state["status"] == "pending":
        if now() >= datetime.fromisoformat(state["expires_at"]):
            view["status"] = "expired"
        else:
            view["approval_digest"] = _digest(state)
    return view


def _check(state, digest):
    if state["status"] != "pending":
        raise ApprovalError("Request already decided. Check its status.")
    if now() >= datetime.fromisoformat(state["expires_at"]):
        raise ApprovalError("Approval expired. Create a new request.")
    if digest != _digest(state) or Plan.model_validate(state["plan"]).scope() != state["scope"]:
        raise ApprovalError("Approval does not match the reviewed plan. Check the request.")


def _review(state):
    # LangGraph re-enters this function on resume. Everything above the pause is pure.
    decision = interrupt(_view(state))
    with span("approval"):
        _check(state, decision["digest"])
        status = "running" if decision["action"] == "approve" else "rejected"
        record({"status": status})
        return {"status": status, "trace_id": decision["trace_id"], "decided_at": now().isoformat()}


def _live_runner():
    """Validate local configuration before consuming an approval. Keep keys out of state."""
    from filing_analyst.llm.settings import Settings
    key = os.getenv("TAVILY_API_KEY") or dotenv_values(PROJECT_ROOT / ".env").get("TAVILY_API_KEY")
    if not key:
        raise ValueError("Set TAVILY_API_KEY before approving research.")
    settings = Settings.from_env()

    def run(plan):
        import httpx
        from filing_analyst.llm.gateway import Gateway
        from .workflow import _execute
        with httpx.Client(trust_env=False) as client:
            return _execute(plan, Gateway(settings), client, key)

    return run


def _publish(state, report, root):
    if (report["status"] not in ("complete", "partial")
            or report["request_id"] != state["request_id"]
            or report["plan_hash"] != Plan.model_validate(state["plan"]).digest
            or report["trace_id"] != state["trace_id"] or report["scope"] != state["scope"]):
        raise ApprovalError("Research report does not match this request.")
    path = save(report, root)
    return {"status": report["status"], "brief": str(path), "usage": report["usage"]}


def _graph(saver):
    """Commit the decision before handing off to the private specialist graph."""
    builder = StateGraph(State)
    builder.add_node("review", _review)
    builder.add_edge(START, "review")
    builder.add_edge("review", END)
    return builder.compile(checkpointer=saver)


def _research(state, root, run):
    try:
        plan = Plan.model_validate(state["plan"])
        if plan.scope() != state["scope"]:
            return {"status": "failed"}
        report = run(plan)
        report["request_id"] = state["request_id"]
        return _publish(state, report, root)
    except Exception:
        # Provider errors can include request bodies. Never persist their text.
        return _restore(state, root, "failed")


def _restore(state, root, fallback):
    # A crash between the JSON write and the final checkpoint needs no new calls.
    try:
        path = root / f"{UUID(state['trace_id'])}.json"
        return _publish(state, json.loads(path.read_bytes()), root)
    except (OSError, ValueError, KeyError, TypeError):
        return {"status": fallback}


class Approvals:
    def __init__(self, owner, *, root=ROOT, runner_factory=_live_runner):
        if not owner or not owner.strip():
            raise ApprovalError("A local owner is required.")
        self.owner = hashlib.sha256(owner.encode()).hexdigest()
        self.root = root
        self.runner_factory = runner_factory

    @contextmanager
    def _session(self, request_id):
        try:
            if str(UUID(request_id)) != request_id:
                raise ValueError
        except (ValueError, TypeError, AttributeError):
            raise ApprovalError("Invalid request ID.") from None
        self.root.mkdir(parents=True, exist_ok=True)
        # Lock across read, resume and final checkpoint. The OS releases it on exit.
        lock = FileLock(self.root / f"{request_id}.lock", timeout=0)
        try:
            with lock, tracing_context(enabled=False), SqliteSaver.from_conn_string(
                    str(self.root / "approvals.sqlite")) as saver:
                yield saver, {"configurable": {"thread_id": request_id}}
        except Timeout:
            raise ApprovalError("Request is busy. Check its status shortly.") from None

    def submit(self, plan: Plan):
        request_id = str(uuid4())
        state = State(request_id=request_id, owner=self.owner, plan=plan.model_dump(mode="json"),
                      scope=plan.scope(), expires_at=(now() + TTL).isoformat(), status="pending")
        with self._session(request_id) as (saver, config):
            graph = _graph(saver)
            graph.invoke(state, config, durability="sync")
            return graph.get_state(config).interrupts[0].value

    def _snapshot(self, graph, config):
        snapshot = graph.get_state(config)
        state = snapshot.values
        if (state.get("owner") != self.owner
                or state.get("request_id") != config["configurable"]["thread_id"]):
            raise ApprovalError("Request unavailable for this owner.")
        return snapshot

    def recent(self):
        """Find IDs after closing a terminal. Decisions always recheck the locked state."""
        db = self.root / "approvals.sqlite"
        if not db.exists():
            return []
        rows, seen = [], set()
        with SqliteSaver.from_conn_string(str(db)) as saver:
            for item in saver.list(None):
                thread = item.config["configurable"]["thread_id"]
                if thread in seen:
                    continue
                seen.add(thread)
                state = item.checkpoint["channel_values"]
                if state.get("owner") != self.owner or state.get("request_id") != thread:
                    continue
                rows.append({"request_id": thread, "status": _view(state)["status"],
                             "plan": state["plan"], "expires_at": state["expires_at"]})
                if len(rows) == 20:
                    break
        return rows

    def status(self, request_id):
        with self._session(request_id) as (saver, config):
            graph = _graph(saver)
            state = self._snapshot(graph, config).values
            if state["status"] == "running":
                # We hold the exclusive lock, so the previous process has stopped.
                update = _restore(state, self.root, "interrupted")
                graph.update_state(config, update, as_node="review")
                state = graph.get_state(config).values
            return _view(state)

    def _pending(self, graph, config, digest):
        snapshot = self._snapshot(graph, config)
        _check(snapshot.values, digest)
        if snapshot.next != ("review",) or len(snapshot.interrupts) != 1:
            raise ApprovalError("No pending review for this request.")
        pause = snapshot.interrupts[0]
        if pause.value != _view(snapshot.values):
            raise ApprovalError("The original review has changed.")
        return pause

    def preflight(self, request_id, digest):
        """Check a queued approval now. The worker rechecks under lock before resuming."""
        with self._session(request_id) as (saver, config):
            self._pending(_graph(saver), config, digest)
            self.runner_factory()

    def decide(self, request_id, digest, action):
        if action not in ("approve", "reject"):
            raise ApprovalError("Choose approve or reject.")
        with self._session(request_id) as (saver, config):
            graph = _graph(saver)
            pause = self._pending(graph, config, digest)
            runner = self.runner_factory() if action == "approve" else None
            with request_trace("filing.research.review") as trace:
                decision = {"digest": digest, "action": action, "trace_id": trace.root["id"]}
                # Persist 'running' before research can start, including on process failure.
                graph.invoke(Command(resume={pause.id: decision}), config, durability="sync")
                state = self._snapshot(graph, config).values
                if (state["status"] == "running" and action == "approve"
                        and state["trace_id"] == decision["trace_id"]):
                    update = _research(state, self.root, runner)
                    graph.update_state(config, update, as_node="review")
                    state = graph.get_state(config).values
                record({"status": state["status"]})
                return _view(state)
