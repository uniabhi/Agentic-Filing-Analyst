"""Run one chat turn with local SQLite thread persistence."""

import argparse
import json
import sys

from langgraph.checkpoint.sqlite import SqliteSaver

from filing_analyst.config import PROJECT_ROOT
from filing_analyst.guardrails.middleware import safe_turn, validate_thread
from filing_analyst.llm.gateway import Gateway
from filing_analyst.llm.settings import Settings
from filing_analyst.observability import request_trace
from .workflow import build_graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--thread", help="Choose a local conversation ID")
    parser.add_argument("--stream", action="store_true", help="Print node progress to stderr")
    parser.add_argument("--mermaid", action="store_true", help="Print the offline workflow diagram")
    args = parser.parse_args()
    if args.mermaid:
        print(build_graph(None).get_graph().draw_mermaid())
        return 0
    if not args.question or not args.thread or not args.thread.strip():
        parser.error("Provide a question and --thread ID")
    db = PROJECT_ROOT / "data" / "runtime" / "threads.sqlite"
    db.parent.mkdir(parents=True, exist_ok=True)
    try:
        validate_thread(args.thread)
        blocked = safe_turn({"question": args.question}, None)["blocked"]
        gateway = None if blocked else Gateway(Settings.from_env())
    except ValueError as error:
        parser.error(str(error))
    config = {"configurable": {"thread_id": args.thread}}
    with SqliteSaver.from_conn_string(str(db)) as saver, request_trace("filing.graph") as trace:
        app = build_graph(gateway, saver)
        for update in app.stream({"question": args.question}, config, stream_mode="updates"):
            if args.stream:
                for node in update:
                    print(node, file=sys.stderr, flush=True)
        state = app.get_state(config).values
    response = {key: state[key] for key in (
        "status", "message", "selected", "query", "reason", "router_usage", "attempts", "result", "notice"
    )}
    print(json.dumps({"trace_id": trace.root["id"], **response}, indent=2))
    return int(state["status"] not in {"answered", "insufficient_evidence", "clarification",
                                       "partial", "compared"})


if __name__ == "__main__":
    raise SystemExit(main())
