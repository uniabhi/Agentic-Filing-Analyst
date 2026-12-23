"""Compare one issuer's Item 1A disclosures across two consecutive fiscal years."""

import argparse
import json

from filing_analyst.guardrails.middleware import validate_input
from filing_analyst.llm.gateway import Gateway
from filing_analyst.llm.settings import Settings
from .report import compare, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ticker")
    parser.add_argument("start", type=int)
    parser.add_argument("end", type=int)
    parser.add_argument("--focus", default="", help="Prioritize review of this topic")
    parser.add_argument("--limit", type=int, choices=range(11), default=0,
                        help="Maximum new logical model calls. Default 0 for offline alignment.")
    args = parser.parse_args()
    try:
        if args.focus:
            validate_input(args.focus)
        gateway = Gateway(Settings.from_env()) if args.limit else None
        report = compare(args.ticker, args.start, args.end, gateway,
                         limit=args.limit, query=args.focus)
        path = save(report)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
    print("Review:", path)


if __name__ == "__main__":
    main()
