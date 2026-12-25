"""Closed research scope. No raw user prompts, file paths or URLs."""
import hashlib
import json
from datetime import date, datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from filing_analyst.ingestion.manifest import resolve

ISSUERS = {
    "MSFT": ("Microsoft", 2025, 2026, ("blogs.microsoft.com", "news.microsoft.com", "www.microsoft.com")),
    "GOOG": ("Google", 2024, 2025, ("blog.google", "cloud.google.com")),
}
TOPICS = {
    "ai-infrastructure": ("AI infrastructure", ("datacenter", "data center", "capacity", "infrastructure")),
    "cybersecurity": ("cybersecurity", ("cyber", "security breach", "security threat")),
    "competition": ("competition", ("competit", "compete")),
}
ATTEMPTS, INPUT_LIMIT, DEADLINE = 12, 20_000, 120
MSFT_RELEASE = "https://www.microsoft.com/en-us/Investor/earnings/FY-2025-Q4/press-release-webcast"


class Plan(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    issuer: Literal["MSFT", "GOOG", "both"]
    topic: Literal["ai-infrastructure", "cybersecurity", "competition"]
    as_of: date

    @property
    def tickers(self):
        return tuple(ISSUERS) if self.issuer == "both" else (self.issuer,)

    @model_validator(mode="after")
    def dates(self):
        if self.as_of > datetime.now(timezone.utc).date():
            raise ValueError("Choose a web publication cutoff no later than today (UTC).")
        return self

    def scope(self):
        tasks = []
        for ticker in self.tickers:
            company, old, new, hosts = ISSUERS[ticker]
            filings = [resolve(ticker, year) for year in (old, new)]
            tasks.append({"issuer": ticker, "item": "1A",
                "periods": [f.period_end for f in filings],
                "accessions": [f.accession for f in filings],
                "fallback_pages": self.fallback_pages(ticker),
                "query": f"{company} {TOPICS[self.topic][0]}",
                "allowed_hosts": list(hosts)})
        return {"tasks": tasks, "search_provider": "Tavily",
                "web_published_through": self.as_of.isoformat(),
                "max_searches": len(tasks), "max_page_fetches": 2 * len(tasks),
                "max_model_attempts": ATTEMPTS, "input_reservation": INPUT_LIMIT,
                "active_seconds": DEADLINE}

    def fallback_pages(self, ticker):
        return [MSFT_RELEASE] if ticker == "MSFT" and self.topic == "ai-infrastructure" else []

    @property
    def digest(self):
        return hashlib.sha256(json.dumps(self.scope(), sort_keys=True).encode()).hexdigest()


def relevance(text, topic):
    lower = text.casefold()
    label, terms = TOPICS[topic]
    return 3 * (label.lower() in lower) + sum(t in lower for t in terms)
