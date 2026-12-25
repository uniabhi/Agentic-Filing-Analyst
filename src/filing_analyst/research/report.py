"""Render only checked evidence and bounded research metadata."""
import html
import json
import re
from uuid import UUID

from filing_analyst.config import PROJECT_ROOT
from filing_analyst.ingestion.download import atomic_write

ROOT = PROJECT_ROOT / "data" / "runtime" / "research"


def prose(value):
    return re.sub(r"([\\\[\]*_~|#\x60])", r"\\\1", html.escape(" ".join(value.split())))


def markdown(report):
    scope = report["scope"]
    subjects = " / ".join(task["query"] for task in scope["tasks"])
    lines = [f"# Item 1A research brief · {subjects}", "", report["notice"], "",
             f"**{report['status'].title()}** · Web publication cutoff {scope['web_published_through']}",
             "", "This review covers one matched risk per issuer. Check the excerpts before "
             "relying on a proposed interpretation. The cutoff applies only to external pages.",
             ""]
    if report.get("recovery"):
        lines += ["The original search returned no eligible URL. External context below "
                  "was recovered from a saved official issuer release.", ""]
    lines += ["## SEC filing findings", ""]
    for row in report["rows"]:
        filing = row["filing"]
        lines += [f"### {row['ticker']} · {filing['status']}", ""]
        if "summary" in filing:
            lines += ["**Proposed reading of the quoted passages**", "", prose(filing["summary"]), ""]
        for year, key in zip(row["periods"], ("old_evidence", "new_evidence")):
            if ref := filing.get(key):
                lines += [f"**FY{year}** [{ref['citation_id']}]({ref['url']})", "",
                          "> " + prose(ref["quote"]), ""]
    lines += ["## External context", "", "Issuer publications can provide context. "
              "They cannot establish what the SEC filings disclosed.", ""]
    for row in report["rows"]:
        context = row["context"]
        lines += [f"### {row['ticker']} · {context['status'].replace('_', ' ')}", ""]
        if page := context.get("page"):
            lines += [f"[{prose(page['title'])}]({page['url']})", "",
                      ("Source selected from the issuer release list." if page.get("discovery") == "issuer_release"
                       else "Source discovered via Tavily."), "",
                      f"Published {page['published']} · Accessed {page['accessed']}", "",
                      "> " + prose(page["quote"]), ""]
    if report["status"] == "partial":
        lines += ["Review incomplete. Missing evidence cannot establish absence or agreement.", ""]
    lines += [f"Trace ID \x60{report['trace_id']}\x60", ""]
    return "\n".join(lines)


def save(report, root=ROOT):
    root.mkdir(parents=True, exist_ok=True)
    path = root / str(UUID(report["trace_id"]))
    atomic_write(path.with_suffix(".json"), json.dumps(report, indent=2).encode())
    atomic_write(path.with_suffix(".md"), markdown(report).encode())
    return path.with_suffix(".md")
