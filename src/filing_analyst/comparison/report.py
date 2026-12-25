"""Generate a coverage-aware inventory with optional bounded semantic review."""

import json
import re
from collections import Counter

from filing_analyst.config import PROJECT_ROOT
from filing_analyst.observability import span, traced
from filing_analyst.guardrails.budget import request_budget
from filing_analyst.guardrails.middleware import validate_input
from filing_analyst.guardrails.policy import NOTICE
from filing_analyst.ingestion.download import atomic_write
from filing_analyst.ingestion.manifest import resolve
from .align import align, inventory, terms
from .classify import citation, review_pair

ROOT = PROJECT_ROOT / "data" / "runtime" / "comparison"


def priority(group, query):
    """Order review work by the question, without filtering either inventory."""
    words = set(re.findall(r"\w+", query.lower())) - {
        "the", "and", "to", "of", "in", "what", "did", "how", "are", "is", "a",
        "risk", "risks", "changed", "change", "compare", "between", "for", "from",
        "microsoft", "alphabet", "msft", "goog", "year", "disclosures",
    }
    words = {w for w in words if not re.fullmatch(r"(?:fy)?\d+", w)}
    def rank(r):
        title = set(re.findall(r"\w+", r.title.lower()))
        body = set(re.findall(r"\w+", r.text.lower()))
        return 4 * len(words & title) + len(words & body)
    return max(rank(r) for r in group.old + group.new)


def unmatched(group, opposite, opposite_count):
    """Require weak semantic and lexical matches before suggesting an absence."""
    risk = (group.old or group.new)[0]
    words = terms(risk.title)
    overlap = max(len(words & terms(p["text"])) / max(1, len(words))
                  for p in opposite["passages"])
    score = group.candidates[0]["score"]
    coverage = {"opposite_accession": opposite["filing"]["accession"],
                "item": "1A", "risks_checked": opposite_count,
                "passages_checked": len(opposite["passages"]),
                "max_title_overlap": round(overlap, 3), "best_score": score,
                "method": "All risk pairs plus title terms against every opposite passage"}
    status = "unresolved"
    if len(words) >= 4 and score < .40 and overlap < .30:
        status = "removed" if group.old else "added"
    return {"status": status, "coverage": coverage, "reason": "absence_review"}


@traced("filing.comparison")
@request_budget(providers=30)
def compare(ticker, start, end, gateway=None, *, limit=2, query="", root=ROOT):
    if query:
        validate_input(query)
    if end != start + 1:
        raise ValueError("Select consecutive fiscal years in ascending order")
    if not 0 <= limit <= 10:
        raise ValueError("Choose a model call limit from 0 to 10")
    older, newer = resolve(ticker, start), resolve(ticker, end)
    old, left = inventory(older)
    new, right = inventory(newer)
    with span("alignment") as run:
        groups = align(left, right)
        run["outputs"] = {"candidate_pairs": len(left) * len(right), "groups": len(groups)}
    budget = {"limit": limit, "calls": 0, "tokens": 0}
    # A persistent failure at the front of the queue must not starve later pairs.
    previous = root / f"{older.ticker}-{start}-{end}.json"
    deferred = set()
    if gateway is not None and previous.exists():
        prior = json.loads(previous.read_bytes())
        deferred = {r["old"][0]["citation_id"] for r in prior["rows"]
                    if r["old"] and r["reason"] in {"gateway_error", "invalid_citation",
                                                    "unsupported_number", "identical_support",
                                                    "unsafe_output", "retry_later"}}
    def later(group):
        return bool(group.old and group.old[0].key in deferred)

    ordered = sorted(groups, key=lambda g: -priority(g, query))
    rows = [None] * len(ordered)
    for index in sorted(range(len(ordered)), key=lambda i: later(ordered[i])):
        group = ordered[index]
        row = {"alignment": group.alignment, "candidates": group.candidates,
               "old": [citation(r.passages[0], old["section_url"]) for r in group.old],
               "new": [citation(r.passages[0], new["section_url"]) for r in group.new]}
        if not group.old or not group.new:
            row.update(unmatched(group, new if group.old else old,
                                 len(right) if group.old else len(left)))
        elif group.alignment != "pair":
            row.update(status="unresolved", reason="alignment_review")
        elif group.old[0].text == group.new[0].text:
            row.update(status="unchanged", reason="identical_text")
        else:
            row.update(review_pair(group, old, new, gateway, budget, root / "cache"))
            if later(group) and row["status"] == "pending":
                row.update(status="unresolved", reason="retry_later")
        row["review_required"] = row["reason"] != "identical_text"
        rows[index] = row
    counts = dict(Counter(row["status"] for row in rows))
    return {"ticker": older.ticker, "notice": NOTICE, "old_period": older.period_end, "offline": gateway is None,
            "new_period": newer.period_end, "old_risks": len(left), "new_risks": len(right),
            "pairs_scored": len(left) * len(right), "budget": budget, "counts": counts,
            "partial": any(r["status"] in {"pending", "unresolved"} for r in rows),
            "rows": rows}


def markdown(report):
    lines = [f"# {report['ticker']} · Item 1A disclosure comparison", "",
             NOTICE, "",
             f"{report['old_period']} → {report['new_period']}", "",
             f"{report['old_risks']} older headings, {report['new_risks']} newer headings. "
             f"{report['pairs_scored']} candidate pairs scored.", "",
             " · ".join(f"{n} {status}" for status, n in report["counts"].items()), "",
             "Review model interpretations against the cited text. Added and removed mean "
             "a possible change in disclosure within Item 1A only. Pending rows await review.", ""]
    for i, row in enumerate(report["rows"], 1):
        lines.extend([f"## {i}. {row['status']} · {row['alignment']}", "",
                      row.get("summary", row["reason"].replace("_", " ")), ""])
        for side in ("old", "new"):
            for ref in row[side]:
                lines.extend([f"**{side.title()}** [{ref['citation_id']}]({ref['url']}) {ref['quote']}", ""])
            if ref := row.get(side + "_evidence"):
                lines.extend([f"> {ref['quote']}", ">", f"> [{ref['citation_id']}]({ref['url']})", ""])
        if "coverage" in row:
            coverage = row["coverage"]
            lines.extend([f"Checked {coverage['risks_checked']} risks in "
                          f"{coverage['opposite_accession']}. Best match score {coverage['best_score']}.", ""])
    return "\n".join(lines)


def save(report, root=ROOT):
    root.mkdir(parents=True, exist_ok=True)
    stem = f"{report['ticker']}-{report['old_period'][:4]}-{report['new_period'][:4]}"
    if report["offline"]:
        stem += "-offline"
    atomic_write(root / f"{stem}.json", json.dumps(report, indent=2, ensure_ascii=False).encode())
    atomic_write(root / f"{stem}.md", markdown(report).encode())
    return root / f"{stem}.md"
