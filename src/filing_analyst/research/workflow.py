"""A bounded coordinator delegates to two Deep Agents specialists using the task tool."""
import json
import operator
from typing import Annotated
from uuid import uuid4

import httpx
from deepagents.backends.state import StateBackend
from deepagents.backends.utils import file_data_to_string
from deepagents.middleware.subagents import SubAgentMiddleware
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from filing_analyst.guardrails.budget import Budget, check_deadline, request_budget, tool_budget
from filing_analyst.guardrails.policy import Blocked, NOTICE
from filing_analyst.llm.gateway import GatewayError
from filing_analyst.observability import record, request_trace, span
from .plan import ATTEMPTS, DEADLINE, INPUT_LIMIT, ISSUERS, TOPICS
from .specialists import filing_tool, select_context, verify_filing
from .web import search_tool


class ResearchState(MessagesState):
    files: Annotated[dict, operator.or_]
    todos: list[str]


def note(state, name):
    return json.loads(file_data_to_string(state["files"][f"/{name}.json"]))


def coordinator(plan, ticker, gateway, filings, web):
    backend = StateBackend()

    def specialist(name):
        def run(state):
            try:
                check_deadline()
                with span(name, "tool"):
                    if name == "filings":
                        result = filings.invoke({"ticker": ticker})
                        if "old_evidence" in result:
                            verify_filing(plan, ticker, result)
                    else:
                        paired = note(state, "filings")
                        pages = web.invoke({"ticker": ticker})
                        result = select_context(gateway, paired, pages)
                    check_deadline()
            except Blocked as exc:
                result = {"status": exc.reason}
            except (httpx.HTTPError, GatewayError, OSError, ValueError, KeyError):
                result = {"status": "unavailable"}
            return {"messages": [AIMessage(content=json.dumps(result))]}
        return RunnableLambda(run)

    roles = {"filings": "Compare a matched risk and cite both Item 1A periods.",
             "web": "Select dated issuer context for the verified pair."}
    middleware = SubAgentMiddleware(backend=backend, subagents=[
        {"name": name, "description": goal, "runnable": specialist(name)}
        for name, goal in roles.items()
    ])
    tasks = ToolNode(middleware.tools, handle_tool_errors=False)

    def delegate(state):
        name = state["todos"][0]
        description = f"{ticker} / {TOPICS[plan.topic][0]}. {roles[name]}"
        args = {"subagent_type": name, "description": description}
        return {"messages": [AIMessage(content="", tool_calls=[
            {"name": "task", "args": args, "id": str(uuid4())}])]}

    def collect(state):
        name, *remaining = state["todos"]
        content = state["messages"][-1].text
        result = json.loads(content)
        backend.write(f"/{name}.json", content)
        if name == "filings" and "old_evidence" not in result:
            remaining = []
        return {"todos": remaining}

    graph = StateGraph(ResearchState)
    graph.add_node("delegate", delegate)
    graph.add_node("task", tasks)
    graph.add_node("collect", collect)
    graph.add_edge(START, "delegate")
    graph.add_edge("delegate", "task")
    graph.add_edge("task", "collect")
    graph.add_conditional_edges("collect", lambda s: "delegate" if s["todos"] else END)
    # The outer approval graph persists only control state, never private notes.
    return graph.compile(checkpointer=False)


def _execute(plan, gateway, client, key):
    """Run inside the durable approval graph after it commits the decision."""
    budget = Budget(providers=ATTEMPTS, tools=8, input_remaining=INPUT_LIMIT)
    rows = []
    with request_trace("filing.research") as trace, request_budget(budget):
        try:
            with tool_budget(DEADLINE, charge=False):
                filings = filing_tool(plan, gateway)
                web = search_tool(plan, client, key)
                for ticker in plan.tickers:
                    check_deadline()
                    graph = coordinator(plan, ticker, gateway, filings, web)
                    state = graph.invoke({"messages": [], "files": {}, "todos": ["filings", "web"]})
                    paired = note(state, "filings")
                    context = (note(state, "web") if "/web.json" in state["files"]
                               else {"status": "skipped"})
                    rows.append({"ticker": ticker, "periods": ISSUERS[ticker][1:3],
                                 "filing": paired, "context": context})
        except Blocked:
            pass
        complete = len(rows) == len(plan.tickers) and all(
            r["filing"]["status"] in ("modified", "unchanged")
            and r["context"]["status"] == "background" for r in rows)
        status = "complete" if complete else "partial"
        record({"status": status})
    return {"scope": plan.scope(), "plan_hash": plan.digest, "trace_id": trace.root["id"],
            "notice": NOTICE, "status": status, "rows": rows,
            "usage": {"provider_attempts": ATTEMPTS - budget.providers,
                      "external_and_filing_calls": 8 - budget.tools,
                      "estimated_input_reserved": INPUT_LIMIT - budget.input_remaining}}
