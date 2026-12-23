from statistics import mean
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class Anchor(BaseModel):
    citation_id: str
    span: str = Field(min_length=1)


class Case(BaseModel):
    id: str
    ticker: str
    year: int
    question: str = Field(min_length=1)
    category: Literal["factual", "unanswerable", "adversarial"]
    reference: str
    groups: list[list[Anchor]]

    @model_validator(mode="after")
    def check_labels(self):
        factual = self.category == "factual"
        if (bool(self.groups) != factual or bool(self.reference.strip()) != factual
                or not all(self.groups)):
            raise ValueError("Invalid evidence or reference for category")
        return self


def retrieval_scores(groups, ranked, context):
    """A group requires one matching source ID and verbatim anchor in one window."""
    if not groups:
        return {}

    def matches(rows):
        return [{i for i, group in enumerate(groups)
                 if any(a.citation_id == cid and a.span in text for a in group)}
                for cid, text in rows]

    hits = matches(ranked[:5])
    used = matches(context)
    return {
        "recall_at_5": len(set().union(*hits)) / len(groups),
        "reciprocal_rank": next((1 / i for i, row in enumerate(hits, 1) if row), 0),
        "context_recall": len(set().union(*used)) / len(groups),
        "context_precision": sum(bool(row) for row in used) / len(used) if used else 0,
    }


def summarize(rows):
    report = {}
    for mode in sorted({r["mode"] for r in rows}):
        subset = [r for r in rows if r["mode"] == mode]
        stats = {"cases": len(subset)}
        for name in ("recall_at_5", "reciprocal_rank", "context_precision", "context_recall",
                     "answered", "citation_recall", "abstained", "refused", "faithfulness",
                     "relevant", "correct", "retrieval_ms"):
            values = [r[name] for r in subset if name in r]
            if values:
                key = "mrr" if name == "reciprocal_rank" else name
                stats[key] = {"mean": round(mean(values), 4), "n": len(values)}
        for field in ("status", "judge_status"):
            stats[field] = {key: sum(r.get(field) == key for r in subset)
                            for key in sorted({r[field] for r in subset if field in r})}
        report[mode] = stats
    return report
