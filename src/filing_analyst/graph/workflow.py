"""LangGraph orchestration for scoped, cited question answering."""

import re
import time
from dataclasses import asdict
from typing import NotRequired, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from filing_analyst.guardrails.budget import tool_budget
from filing_analyst.guardrails.middleware import GuardedGraph, validate_input, validate_output
from filing_analyst.guardrails.policy import Blocked, MESSAGES, NOTICE, check_evidence_text
from filing_analyst.ingestion.manifest import resolve
from filing_analyst.llm.gateway import GatewayError
from filing_analyst.observability import node_span
from filing_analyst.rag.ask import Result, generate
from filing_analyst.rag.context import Evidence, aggregate, read_source
from .routing import Decision, ROUTER, mentions, scope
from .tools import make_tools


class Turn(TypedDict):
    question: str
    blocked: NotRequired[str]


class State(Turn, total=False):
    memory: dict
    selected: dict
    query: str
    route: str
    reason: str
    router_usage: dict
    message: str
    status: str
    payload: dict
    evidence: list[dict]
    attempts: list[dict]
    result: dict
    notice: str


def prepare(state):
    question = state["question"].strip()
    previous = state.get("memory", {})
    # Checkpoints retain keys omitted by updates. Clear every turn-local field.
    update = dict(selected={}, query=question, route="", reason="", router_usage={},
                  message="", status="running", payload={}, evidence=[], attempts=[], result={},
                  notice=NOTICE)
    if state.get("blocked"):
        return {**update, "message": MESSAGES[state["blocked"]]}
    if not question or len(question) > 1200:
        return {**update, "message": "Provide a question with 1 to 1200 characters."}
    scope_only = re.fullmatch(
        r"(?:\b(?:msft|microsoft|googl?|google|alphabet|for|in|and|fy\s*\d{4}|\d{4})\b[\s,.?!]*)+",
        question, re.I,
    )
    if previous.get("pending") and scope_only and any(mentions(question)):
        question = f"{previous['pending']} ({question})"
    try:
        validate_input(question)
        if previous.get("previous"):
            validate_input(previous["previous"])
    except Blocked as exc:
        return {**update, "query": "", "message": str(exc), "blocked": exc.reason, "memory": {}}
    tickers, years = mentions(question)
    if len(years) == 2 and len(tickers) <= 1:
        ticker = next(iter(tickers), previous.get("ticker"))
        start, end = sorted(years)
        if not ticker:
            return {**update, "message": "Which company should I compare, MSFT or GOOG?",
                    "memory": {"pending": question}}
        try:
            resolve(ticker, start)
            resolve(ticker, end)
        except ValueError as error:
            return {**update, "message": str(error), "memory": {}}
        if end != start + 1:
            return {**update, "message": "Choose consecutive fiscal years.", "memory": {}}
        return {**update, "selected": {"ticker": ticker, "start": start, "end": end},
                "query": question, "route": "compare",
                "reason": "Two fiscal years for one issuer. Compare all Item 1A risks."}
    selected, message = scope(question, previous)
    if message:
        memory = dict(selected)
        if selected and not (selected.get("ticker") and mentions(question)[1]):
            memory["pending"] = question
        return {**update, "message": message, "memory": memory}
    return {**update, "selected": selected, "query": question}


def clarify(state):
    if state.get("blocked") and state["blocked"] != "length":
        return failed(state["message"], "blocked")
    return {"status": "clarification", "message": state["message"] or
            "Please ask a specific question about one filing's Item 1A risk disclosures.",
            "memory": state.get("memory", {}) if state["message"] else {}}


def failed(message, status="gateway_error"):
    return {"status": status, "message": message, "payload": {}, "evidence": [], "result": {}}


def check_evidence(state):
    payload = state["payload"]
    item = resolve(**state["selected"])
    try:
        source = read_source(item)
        hits = [(row["score"], Document(page_content=row["text"], metadata=row["metadata"]))
                for row in payload["hits"]]
        evidence = aggregate(hits, source)
    except Blocked as exc:
        return failed(str(exc), "blocked")
    except (KeyError, ValueError, OSError):
        return failed("Could not validate local evidence. Check the parsed filing and index.",
                      "data_error")
    return {"evidence": [asdict(e) for e in evidence], "payload": {}}


def after_generation(state):
    if state["status"] == "insufficient_evidence" and len(state["attempts"]) == 1:
        return "alternate"
    return "finish"


def alternate(state):
    return {"route": "tree" if state["route"] == "dense" else "dense",
            "result": {}, "status": "running", "evidence": []}


def finish(state):
    update = {"payload": {}, "evidence": []}
    if state["status"] == "answered":
        update["memory"] = {**state["selected"], "previous": state["query"]}
    return update


def build_graph(gateway, checkpointer=None, *, tools=None, comparison_limit=2, allow_comparison=True):
    tools = tools if tools is not None else make_tools(gateway)

    def compare_years(state):
        if not allow_comparison:
            return failed("Submit two fiscal years to /compare-years.", "clarification")
        from filing_analyst.comparison.report import compare, save
        try:
            report = compare(**state["selected"], gateway=gateway,
                             limit=comparison_limit, query=state["query"])
            path = save(report)
        except Blocked as exc:
            return failed(str(exc), "blocked")
        except (ValueError, OSError, KeyError):
            return failed("Comparison failed. Check the parsed filings, indexes and cache.",
                          "data_error")
        # Keep the full inventory on disk and only a short preview in checkpoints.
        rows = report.pop("rows")
        report["review_file"] = str(path)
        report["preview"] = [{k: v for k, v in row.items() if k != "candidates"}
                             for row in rows[:3]]
        return {"status": "partial" if report["partial"] else "compared",
                "result": report, "memory": {"ticker": report["ticker"]}}

    def route(state):
        selected = state["selected"]
        messages = ROUTER.format_messages(**selected, question=state["query"],
                                          previous=state.get("memory", {}).get("previous", ""))
        try:
            decision, usage = gateway.structured(messages, Decision, role="router")
            validate_input(decision.query)
            validate_output(decision.reason)
        except Blocked as exc:
            return failed(str(exc), "blocked")
        except GatewayError as error:
            return failed(str(error))
        update = {"reason": decision.reason, "router_usage": asdict(usage)}
        tickers, years = mentions(decision.query)
        if (decision.route == "clarify" or not decision.query.strip()
                or tickers - {selected["ticker"]} or years - {selected["year"]}):
            return {**update, "route": "clarify"}
        if re.search(r"\bitem\s+1a\b", state["query"], re.I):
            return {"route": "tree", "query": decision.query, "router_usage": asdict(usage),
                    "reason": "The request explicitly names Item 1A."}
        return {**update, "route": decision.route, "query": decision.query}

    def fetch(state):
        mode = state["route"]
        started = time.perf_counter()
        try:
            if mode not in {"tree", "dense"} or any(a["mode"] == mode for a in state["attempts"]):
                raise Blocked("tool")
            validate_input(state["query"])
            resolve(**state["selected"])
            with tool_budget():
                data = tools[mode].invoke({"query": state["query"], **state["selected"]})
            if len(data["hits"]) > 5:
                raise Blocked("tool")
            for hit in data["hits"]:
                if len(hit["text"]) > 8000:
                    raise Blocked("tool")
                check_evidence_text(hit["text"])
        except Blocked as exc:
            return failed(str(exc), "blocked")
        except GatewayError as error:
            return failed(str(error))
        except (OSError, ValueError, KeyError):
            return failed("Retrieval failed. Check query length and local filing data.", "data_error")
        attempt = {"mode": mode, "retrieved": len(data["hits"]),
                   "retrieval_ms": round((time.perf_counter() - started) * 1000),
                   "navigation": data["navigation"]}
        return {"payload": data, "attempts": [*state["attempts"], attempt]}

    def respond(state):
        item = resolve(**state["selected"])
        attempt = state["attempts"][-1]
        result = Result(ticker=item.ticker, period_end=item.period_end,
                        status="insufficient_evidence", evidence_count=0, **attempt)
        evidence = [Evidence(**e) for e in state["evidence"]]
        generate(state["query"], evidence, result, gateway)
        summary = {key: getattr(result, key) for key in
                   ("status", "mode", "retrieved", "retrieval_ms", "generation_ms", "reported_tokens")}
        return {"result": result.model_dump(), "status": result.status,
                "message": result.error or "",
                "attempts": [*state["attempts"][:-1], summary], "evidence": []}

    graph = StateGraph(State, input_schema=Turn)
    for name, node in [("prepare", prepare), ("route", route), ("clarify", clarify),
                       ("dense", fetch), ("tree", fetch), ("check_evidence", check_evidence),
                       ("generate", respond), ("alternate", alternate), ("finish", finish)]:
        graph.add_node(name, node_span(name, node))
    graph.add_edge(START, "prepare")
    graph.add_node("compare", node_span("compare", compare_years))
    graph.add_conditional_edges("prepare", lambda s: "clarify" if s["message"] else s["route"] or "route",
                                ["clarify", "route", "compare"])
    graph.add_edge("compare", END)
    graph.add_conditional_edges("route", lambda s: s["route"] or "finish",
                                ["dense", "tree", "clarify", "finish"])
    for name in ("dense", "tree"):
        graph.add_conditional_edges(name, lambda s: "check_evidence" if s["payload"] else "finish",
                                    ["check_evidence", "finish"])
    graph.add_conditional_edges("check_evidence",
                                lambda s: "generate" if s["status"] == "running" else "finish",
                                ["generate", "finish"])
    graph.add_conditional_edges("generate", after_generation, ["alternate", "finish"])
    graph.add_conditional_edges("alternate", lambda s: s["route"], ["dense", "tree"])
    graph.add_edge("clarify", END)
    graph.add_edge("finish", END)
    return GuardedGraph(graph.compile(checkpointer=checkpointer))
