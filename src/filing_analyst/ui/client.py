"""Only the configured FastAPI server receives the session's client key."""
import os
from urllib.parse import urlsplit

import httpx

from filing_analyst.config import PROJECT_ROOT


class ApiError(Exception):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


ERRORS = {
    401: "Enter a valid client key in the sidebar.",
    403: "This API accepts local connections only.",
    404: "No matching record was found for this account.",
    409: "The request has changed or expired. Reopen it from Run history.",
    422: "Check the question, selected company, years and input length.",
    429: "The local worker is busy. Try again shortly.",
    503: "Check the API configuration, local indexes and model availability.",
}


class Client:
    def __init__(self, key=""):
        self.base = os.getenv("FILING_API_URL", "http://127.0.0.1:8000").rstrip("/")
        self.headers = {"X-API-Key": key} if key else {}

    def request(self, path, body=None, *, download=False):
        try:
            response = httpx.request("GET" if body is None else "POST", self.base + path,
                                     headers=self.headers, json=body, trust_env=False,
                                     timeout=httpx.Timeout(180, connect=3))
            if response.status_code >= 300:
                raise ApiError(response.status_code, ERRORS.get(response.status_code, "API request failed."))
            return response.content if download else response.json()
        except httpx.TimeoutException:
            raise ApiError(0, "Request timed out. Check Run history before submitting again.") from None
        except (httpx.HTTPError, ValueError, UnicodeError):
            raise ApiError(0, "Cannot reach FastAPI. Start the API and retry.") from None


def safe_link(url):
    try:
        parts = urlsplit(url)
        if parts.scheme == "https" and parts.netloc in {
            "www.sec.gov", "www.microsoft.com", "news.microsoft.com", "blogs.microsoft.com",
            "blog.google", "cloud.google.com",
        }:
            return url
    except ValueError:
        pass
    return None


def years(filings, ticker):
    return sorted([int(f["period_end"][:4]) for f in filings if f["ticker"] == ticker], reverse=True)


def pilot(name="retrieval_pilot"):
    import json
    return json.loads((PROJECT_ROOT / "benchmarks" / (name + ".json")).read_bytes())
