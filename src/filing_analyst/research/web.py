"""Tavily discovers URLs. Only dated, directly fetched issuer HTML supplies evidence."""
import json
import re
from datetime import date, datetime, timezone
from urllib.parse import urlsplit

import httpx
from bs4 import BeautifulSoup
from langchain_core.tools import tool

from filing_analyst.guardrails.budget import check_deadline, consume
from filing_analyst.guardrails.policy import Blocked, check_evidence_text
from filing_analyst.observability import span
from .plan import ISSUERS, TOPICS, relevance

SEARCH = "https://api.tavily.com/search"
MSFT_RELEASE = "https://www.microsoft.com/en-us/Investor/earnings/FY-2025-Q4/press-release-webcast"


def allowed(url, ticker):
    if not isinstance(url, str) or len(url) > 500 or not re.fullmatch(
            r"https://[a-z0-9.-]+/[a-zA-Z0-9/_~.-]+", url):
        return False
    parts = urlsplit(url)
    return parts.netloc in ISSUERS[ticker][3] and ".." not in parts.path


def fetch(client, method, url, mime, limit, **kwargs):
    consume("tools")
    with span("tavily" if method == "POST" else "issuer_page", "tool"):
        with client.stream(method, url, follow_redirects=False, timeout=8, **kwargs) as response:
            if response.status_code != 200 or response.headers.get(
                    "content-type", "").split(";")[0].lower() != mime:
                raise ValueError("Unexpected response")
            data = bytearray()
            for chunk in response.iter_bytes(chunk_size=16384):
                check_deadline()
                if len(data) + len(chunk) > limit:
                    raise ValueError("Response too large")
                data.extend(chunk)
            return bytes(data)


def publication_date(soup, url):
    stamp = soup.select_one('meta[property="article:published_time"],meta[itemprop="datePublished"],'
                            'meta[name="datePublished"],meta[name="pubdate"]')
    if stamp is None:
        stamp = soup.select_one("time[datetime].published, time[itemprop=datePublished]")
    if stamp:
        return date.fromisoformat((stamp.get("content") or stamp.get("datetime", ""))[:10])
    # This investor release has a dateline, but no machine-readable publication date.
    if url == MSFT_RELEASE:
        for p in soup.select("p"):
            text = " ".join(p.get_text(" ", strip=True).split())
            match = re.match(r"REDMOND, Wash\. [—–-] ([A-Za-z]+ \d{1,2}, \d{4}) [—–-] Microsoft Corp\.", text)
            if match:
                return datetime.strptime(match[1], "%B %d, %Y").date()
    return None


def article(body, url, plan, ticker):
    if not allowed(url, ticker):
        return None
    soup = BeautifulSoup(body, "lxml")
    for tag in soup.select("script,style,nav,footer,aside,form,[hidden],[aria-hidden=true]"):
        tag.decompose()
    published = publication_date(soup, url)
    if not published or published > plan.as_of:
        return None
    title = " ".join(soup.title.stripped_strings)[:180] if soup.title else ""
    if not title:
        return None
    check_evidence_text(title)
    paragraphs = []
    for p in (soup.find("article") or soup.find("main") or soup).find_all("p"):
        text = " ".join(p.get_text(" ", strip=True).split())
        if 45 <= len(text) <= 900 and relevance(text, plan.topic):
            check_evidence_text(text)
            paragraphs.append(text)
    if not paragraphs:
        return None
    quote = max(paragraphs, key=lambda t: relevance(t, plan.topic))
    return dict(title=title, url=url, published=published.isoformat(), quote=quote,
                accessed=datetime.now(timezone.utc).isoformat())


def search_tool(plan, client, key):
    searched = set()

    @tool
    def search_web(ticker: str) -> list[dict]:
        """Find dated issuer context for one authorized issuer and the fixed topic."""
        if ticker not in plan.tickers or ticker in searched:
            raise Blocked("tool")
        searched.add(ticker)
        company, _, _, hosts = ISSUERS[ticker]
        payload = {"query": f"{company} {TOPICS[plan.topic][0]}", "include_domains": list(hosts),
                   "max_results": 6, "search_depth": "basic", "include_answer": False,
                   "include_raw_content": False}
        raw = fetch(client, "POST", SEARCH, "application/json", 300_000,
                    headers={"Authorization": f"Bearer {key}"}, json=payload)
        results = json.loads(raw)
        if not isinstance(results, dict) or not isinstance(results.get("results"), list):
            raise ValueError("Malformed search response")
        pages, seen = [], set()
        urls = [r.get("url") for r in results["results"] if isinstance(r, dict)]
        if ticker == "MSFT" and plan.topic == "ai-infrastructure":
            urls.append(MSFT_RELEASE)
        for url in urls:
            if not allowed(url, ticker) or url in seen:
                continue
            seen.add(url)
            try:
                html = fetch(client, "GET", url, "text/html", 2_000_000)
                page = article(html, url, plan, ticker)
                if page:
                    page["discovery"] = "issuer_release" if url == MSFT_RELEASE else "tavily"
                    pages.append(page)
            except Blocked as error:
                if error.reason != "unsafe_evidence":
                    raise
            except (ValueError, httpx.HTTPError):
                pass
            if len(seen) == 2:
                break
        return pages

    return search_web
