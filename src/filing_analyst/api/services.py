"""Adapt the existing graph and approval services without exposing private state."""
import hashlib
import json
from functools import cached_property
from threading import Lock

from langgraph.checkpoint.sqlite import SqliteSaver

from filing_analyst.graph.routing import mentions
from filing_analyst.graph.workflow import build_graph
from filing_analyst.guardrails.middleware import validate_input
from filing_analyst.guardrails.policy import Blocked
from filing_analyst.ingestion.manifest import read_manifest
from filing_analyst.llm.gateway import Gateway, GatewayError
from filing_analyst.llm.settings import Settings
from filing_analyst.observability import request_trace
from filing_analyst.rag.context import read_source
from filing_analyst.research.approval import ApprovalError, Approvals
from .jobs import Busy, Conflict, Missing
from .schemas import Answer, Answers, Evidence, Review, Run, thread_label


class Unavailable(Exception):
    pass


class Invalid(Exception):
    pass


def check_index(item):
    from filing_analyst.retrieval.dense import load_index
    load_index(item)


def readiness():
    try:
        Settings.from_env()
        configured = True
    except ValueError:
        configured = False
    try:
        for item in read_manifest():
            read_source(item)
            check_index(item)
        indexed = True
    except (OSError, KeyError, ValueError, RuntimeError, ImportError):
        indexed = False
    return {"ready": indexed and configured, "model_config": configured, "indexes": indexed}


def evidence(citation_id):
    accession = citation_id.partition(":")[0]
    item = next((f for f in read_manifest() if f.accession == accession), None)
    if not item:
        raise Missing
    source = read_source(item)
    row = next((p for p in source["passages"] if p["id"] == citation_id), None)
    if not row:
        raise Missing
    return Evidence(citation_id=citation_id, ticker=item.ticker, period_end=item.period_end,
                    excerpt=row["text"], section_path=row["section_path"],
                    start=row["start"], end=row["end"], url=source["section_url"])


class Services:
    def __init__(self, root):
        self.root = root
        self.ask_lock = Lock()

    @cached_property
    def gateway(self):
        return Gateway(Settings.from_env())

    def structured(self, *args, **kwargs):
        # Lazy initialization lets blocked and incomplete turns work without keys.
        try:
            return self.gateway.structured(*args, **kwargs)
        except ValueError:
            raise GatewayError("Model configuration unavailable") from None

    def ask(self, owner, body):
        try:
            validate_input(body.question)
        except Blocked as exc:
            return Answers(thread_id=body.thread_id, answers=[Answer(status="blocked", message=str(exc))])
        tickers, years = mentions(body.question)
        if any(tickers - {s.ticker} or years - {s.year} for s in body.scopes):
            raise Invalid
        if not self.ask_lock.acquire(blocking=False):
            raise Busy
        try:
            with SqliteSaver.from_conn_string(str(self.root / "threads.sqlite")) as saver:
                graph = build_graph(self, saver, allow_comparison=False)
                answers = []
                for scope in body.scopes or [None]:
                    question = body.question
                    branch = "single"
                    if scope:
                        question = f"{scope.ticker} FY{scope.year} {question}"
                        if len(question) > 1200:
                            raise Invalid
                        if len(body.scopes) == 2:
                            branch = scope.ticker
                    digest = hashlib.sha256(f"{owner}:{body.thread_id}:{branch}".encode()).hexdigest()
                    thread = thread_label(digest)
                    with request_trace("filing.ask") as trace:
                        state = graph.invoke({"question": question}, {"configurable": {"thread_id": thread}})
                    result = state["result"]
                    error = state["status"] in ("gateway_error", "data_error")
                    answers.append(Answer(status=state["status"], trace_id=trace.root["id"],
                        message="Dependency unavailable" if error else state["message"],
                        ticker=result.get("ticker") or state["selected"].get("ticker"),
                        period_end=result.get("period_end"), mode=result.get("mode"),
                        reported_tokens=result.get("reported_tokens"),
                        claims=result.get("claims", []) if state["status"] == "answered" else []))
            if all(a.status in ("gateway_error", "data_error") for a in answers):
                raise Unavailable
            return Answers(thread_id=body.thread_id, answers=answers)
        finally:
            self.ask_lock.release()

    def compare(self, run_id, body):
        from filing_analyst.comparison.report import compare
        with request_trace("filing.compare") as trace:
            report = compare(body.ticker, body.start, body.end,
                             gateway=self.gateway if body.limit else None,
                             query=body.focus, limit=body.limit, root=self.root / "comparison")
        return Run(run_id=run_id, kind="comparison", report=report, trace_id=trace.root["id"],
                   status="partial" if report["partial"] else "complete")

    def approvals(self, owner):
        return Approvals(owner, root=self.root / "research")

    def research_state(self, state):
        run = Run(run_id=state["request_id"], kind="research", status=state["status"],
                  trace_id=state.get("trace_id"))
        if run.status == "pending":
            run.review = Review.model_validate(state)
        if run.status in ("complete", "partial"):
            path = self.root / "research" / f"{run.trace_id}.json"
            data = json.loads(path.read_bytes())
            if data["request_id"] != run.run_id or data["trace_id"] != run.trace_id:
                raise Unavailable
            run.report = data
        return run

    def restore(self, owner, run_id):
        return self.research_state(self.approvals(owner).status(run_id))

    def decide(self, owner, run_id, body):
        try:
            state = self.approvals(owner).decide(run_id, body.approval_digest, body.decision)
        except ApprovalError:
            current = self.restore(owner, run_id)
            if current.status == "expired":
                return current
            raise Conflict from None
        return self.research_state(state)
