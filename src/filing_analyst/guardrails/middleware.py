"""LangChain middleware hooks adapted to the custom synchronous StateGraph."""

import re
from contextvars import copy_context

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.runtime import Runtime

from filing_analyst.observability import request_trace
from .budget import request_budget
from .policy import Blocked, check_output, check_question, screen


class FilingMiddleware(AgentMiddleware):
    def before_agent(self, state, runtime):
        check_question(state["messages"][-1].text)

    def after_agent(self, state, runtime):
        check_output(state["messages"][-1].text)


policy = FilingMiddleware()


def validate_input(question):
    if not isinstance(question, str):
        raise Blocked("length")
    policy.before_agent({"messages": [HumanMessage(content=question)]}, Runtime())


def validate_output(text):
    policy.after_agent({"messages": [AIMessage(content=text)]}, Runtime())


def validate_thread(thread):
    if not isinstance(thread, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", thread):
        raise ValueError("Use a non-sensitive thread ID of 1–64 letters, digits, underscores or dashes")
    screen(thread)


def safe_turn(turn, config):
    if config and "thread_id" in config.get("configurable", {}):
        validate_thread(config["configurable"]["thread_id"])
    try:
        validate_input(turn.get("question"))
    except Blocked as exc:
        # LangGraph may checkpoint inputs before its first node runs.
        return {"question": "", "blocked": exc.reason}
    return {"question": turn["question"], "blocked": ""}


class GuardedGraph:
    """Provide only the sync graph operations used by the project."""

    def __init__(self, graph):
        self._graph = graph

    def invoke(self, turn, config=None, **kwargs):
        self._check_mode(kwargs)
        with request_trace("filing.graph"), request_budget():
            return self._graph.invoke(safe_turn(turn, config), config, **kwargs)

    def stream(self, turn, config=None, **kwargs):
        self._check_mode(kwargs)
        def steps():
            with request_trace("filing.graph"), request_budget():
                yield from self._graph.stream(safe_turn(turn, config), config, **kwargs)

        # Keep budgets and the active span isolated between successive yields.
        context = copy_context()
        stream = steps()
        try:
            while True:
                try:
                    update = context.run(next, stream)
                except StopIteration:
                    return
                yield update
        finally:
            context.run(stream.close)

    @staticmethod
    def _check_mode(kwargs):
        # Raw token streams can disclose drafts before claim validation.
        if kwargs.get("stream_mode") not in (None, "updates", "values"):
            raise ValueError("Use updates or values for validated graph state")

    def get_state(self, config):
        return self._graph.get_state(config)

    def get_graph(self, **kwargs):
        return self._graph.get_graph(**kwargs)
