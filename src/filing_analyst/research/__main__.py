"""Create, inspect or decide a persistent research request."""
import argparse
import getpass
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone

from .approval import Approvals
from .plan import Plan, TOPICS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    create = commands.add_parser("plan", help="Save a plan without calling providers")
    issuers = ("MSFT", "GOOG", "both")
    create.add_argument("issuer", choices=issuers)
    create.add_argument("topic", choices=TOPICS)
    create.add_argument("--as-of", default=datetime.now(timezone.utc).date().isoformat())
    commands.add_parser("list", help="Show your 20 most recent requests")
    for action in ("status", "approve", "reject"):
        command = commands.add_parser(action)
        command.add_argument("request_id")
        if action != "status":
            command.add_argument("digest", help="Approval digest from this request")
    argv = sys.argv[1:]
    if argv and argv[0] in issuers:
        argv.insert(0, "plan")  # preserve the Phase 12 preview syntax
    args = parser.parse_args(argv)
    try:
        owner = f"{os.getenv('USERDOMAIN', '')}/{getpass.getuser()}"
        requests = Approvals(owner)
        if args.action == "list":
            print(json.dumps(requests.recent(), indent=2))
            return 0
        if args.action == "plan":
            result = requests.submit(Plan(issuer=args.issuer, topic=args.topic, as_of=args.as_of))
        elif args.action == "status":
            result = requests.status(args.request_id)
        else:
            result = requests.decide(args.request_id, args.digest, args.action)
    except (ValueError, OSError, sqlite3.Error) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return int(result["status"] in ("interrupted", "failed", "expired"))


if __name__ == "__main__":
    raise SystemExit(main())
