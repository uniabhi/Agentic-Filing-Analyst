"""Public HTTP contracts. Never expose graph checkpoints or filesystem paths."""
from datetime import date, datetime, timezone
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from filing_analyst.guardrails.middleware import validate_thread
from filing_analyst.guardrails.policy import NOTICE
from filing_analyst.ingestion.manifest import resolve
from filing_analyst.rag.ask import CitedClaim
from filing_analyst.research.plan import Plan


def thread_label(hex_id):
    """Avoid false matches on long numeric runs in the thread PII filter."""
    return hex_id.translate(str.maketrans("0123456789", "ghijklmnop"))


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Scope(Input):
    ticker: Literal["MSFT", "GOOG"]
    year: int = Field(strict=True)

    @model_validator(mode="after")
    def available(self):
        resolve(self.ticker, self.year)
        return self


class Ask(Input):
    question: str = Field(min_length=1, max_length=1200, examples=["What are the AI risks?"])
    thread_id: str = Field(default_factory=lambda: thread_label(uuid4().hex), max_length=64)
    scopes: list[Scope] = Field(default_factory=list, max_length=2,
                               description="Use two different issuers for independent peer answers.")

    @field_validator("thread_id")
    @classmethod
    def safe_thread(cls, value):
        validate_thread(value)
        return value

    @model_validator(mode="after")
    def distinct(self):
        if len({s.ticker for s in self.scopes}) != len(self.scopes):
            raise ValueError("Use compare-years for the same issuer.")
        return self


class Answer(BaseModel):
    status: str
    message: str = ""
    ticker: str | None = None
    period_end: date | None = None
    mode: str | None = None
    claims: list[CitedClaim] = Field(default_factory=list)
    reported_tokens: int | None = None
    trace_id: str | None = None


class Answers(BaseModel):
    thread_id: str
    answers: list[Answer]
    notice: str = NOTICE


class Comparison(Input):
    ticker: Literal["MSFT", "GOOG"]
    start: int = Field(strict=True)
    end: int = Field(strict=True)
    focus: str = Field(default="", max_length=1200)
    limit: int = Field(default=0, ge=0, le=10, strict=True,
                       description="New model reviews. Zero runs offline.")

    @model_validator(mode="after")
    def consecutive(self):
        if self.end != self.start + 1:
            raise ValueError("Expected two consecutive years.")
        resolve(self.ticker, self.start)
        resolve(self.ticker, self.end)
        return self


class Research(Plan):
    as_of: date = Field(default_factory=lambda: datetime.now(timezone.utc).date())


class Decision(Input):
    decision: Literal["approve", "reject"]
    approval_digest: str = Field(pattern="^[0-9a-f]{64}$")


class Review(BaseModel):
    scope: dict
    expires_at: datetime
    approval_digest: str


class Run(BaseModel):
    run_id: str
    kind: Literal["comparison", "research"]
    status: Literal["pending", "queued", "running", "partial", "complete", "expired",
                    "rejected", "failed", "interrupted"]
    review: Review | None = None
    trace_id: str | None = None
    report: dict | None = None


class RunSummary(BaseModel):
    run_id: str
    kind: str
    status: str
    subject: str


class Filing(BaseModel):
    ticker: str
    period_end: date
    accession: str
    url: str
    item: str = "1A"
    corpus_version: str
    risk_count: int | None = None
    passage_count: int | None = None


class Evidence(BaseModel):
    citation_id: str
    ticker: str
    period_end: date
    section_path: list[str]
    excerpt: str
    start: int
    end: int
    url: str
