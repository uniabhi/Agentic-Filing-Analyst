"""Preview a scoped plan. Execute only with its exact approval digest."""
import argparse
import json
import os
from datetime import datetime, timezone

import httpx
from dotenv import dotenv_values

from filing_analyst.config import PROJECT_ROOT
from .plan import Plan, TOPICS
from .report import save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("issuer", choices=["MSFT", "GOOG", "both"])
    parser.add_argument("topic", choices=TOPICS)
    parser.add_argument("--as-of", default=datetime.now(timezone.utc).date().isoformat())
    parser.add_argument("--approve", help="Exact digest from the preview")
    args = parser.parse_args()
    try:
        plan = Plan(issuer=args.issuer, topic=args.topic, as_of=args.as_of)
        if args.approve is None:
            print(json.dumps({"scope": plan.scope(), "approval_digest": plan.digest}, indent=2))
            return
        if args.approve != plan.digest:
            parser.error("Plan changed. Preview again before approval.")
        key = os.getenv("TAVILY_API_KEY") or dotenv_values(PROJECT_ROOT / ".env").get("TAVILY_API_KEY")
        if not key:
            parser.error("Set TAVILY_API_KEY for approved live research.")
        from filing_analyst.llm.gateway import Gateway
        from filing_analyst.llm.settings import Settings
        from .workflow import execute
        gateway = Gateway(Settings.from_env())
        with httpx.Client(trust_env=False) as client:
            report = execute(plan, args.approve, gateway, client, key)
        print(json.dumps({"status": report["status"], "usage": report["usage"],
                          "brief": str(save(report))}, indent=2))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
