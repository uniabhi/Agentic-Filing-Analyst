"""Single-process FastAPI adapter. Start with uv run --locked python -m filing_analyst.api."""
import asyncio
import hashlib
import json
import os
import secrets
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from uuid import UUID

from dotenv import dotenv_values
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.security import APIKeyHeader
from starlette.middleware.trustedhost import TrustedHostMiddleware

from filing_analyst.config import PROJECT_ROOT
from filing_analyst.guardrails.middleware import validate_input
from filing_analyst.guardrails.policy import Blocked
from filing_analyst.ingestion.manifest import read_manifest
from filing_analyst.ingestion.parse import VERSION
from filing_analyst.llm.settings import Settings
from filing_analyst.rag.context import read_source
from filing_analyst.research.approval import ApprovalError
from .jobs import Busy, Conflict, Jobs, Missing
from .schemas import Answers, Ask, Comparison, Decision, Evidence, Filing, Research, Run, RunSummary
from .services import Invalid, Services, Unavailable, evidence, readiness


def create_app(*, root=PROJECT_ROOT / "data" / "runtime" / "api", keys=None, capacity=4):
    jobs = Jobs(root, capacity)
    services = Services(root)
    if keys is None:
        raw = os.getenv("FILING_API_KEYS", dotenv_values(PROJECT_ROOT / ".env").get("FILING_API_KEYS"))
        keys = [v.strip() for v in (raw or "").split(",") if v.strip()]
    header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def identity(request: Request, token: str | None = Depends(header)):
        if keys:
            if token and any(secrets.compare_digest(token.encode(), k.encode()) for k in keys):
                return hashlib.sha256(token.encode()).hexdigest()
            raise HTTPException(401, "A valid API key is required")
        if not request.client or request.client.host not in ("127.0.0.1", "::1", "testclient"):
            raise HTTPException(403, "Local access only")
        return "local"

    @asynccontextmanager
    async def lifespan(app):
        with jobs.start(services.restore):
            yield

    app = FastAPI(title="Agentic Filing Analyst", version="0.1.0", lifespan=lifespan,
                  description="Item 1A evidence, comparisons and approved issuer research.")
    app.state.services = services
    app.state.jobs = jobs
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, error):
        # FastAPI's default validation output includes the rejected input.
        fields = [{"location": list(e["loc"][:1] if e["type"] == "extra_forbidden"
                                    else e["loc"][:2]), "code": e["type"]} for e in error.errors()]
        return JSONResponse({"detail": "Invalid request", "fields": fields}, status_code=422)

    def handler(code, message):
        async def respond(request, error):
            return JSONResponse({"detail": message}, status_code=code)
        return respond

    for error, code, message in [
        (Missing, 404, "Resource not found"), (Conflict, 409, "Stale or unavailable decision"),
        (ApprovalError, 409, "Stale or unavailable decision"), (Busy, 429, "Local capacity reached"),
        (Invalid, 422, "Question conflicts with the selected scope"),
        (Blocked, 422, "Input failed policy checks"),
        (Unavailable, 503, "Dependency unavailable"), (OSError, 503, "Local storage unavailable"),
        (sqlite3.Error, 503, "Local database unavailable"), (ValueError, 503, "Configuration or data unavailable"),
        (Exception, 500, "Internal service error"),
    ]:
        app.add_exception_handler(error, handler(code, message))

    @app.get("/health", tags=["System"])
    def health():
        return {"status": "ok"}

    @app.get("/ready", tags=["System"], responses={503: {"description": "Missing model settings or indexes"}})
    def ready(response: Response, owner: str = Depends(identity)):
        checks = readiness()
        if not checks["ready"]:
            response.status_code = 503
        return checks

    @app.get("/filings", tags=["Filings"])
    def filings(stats: bool = False, owner: str = Depends(identity)) -> list[Filing]:
        results = []
        for f in read_manifest():
            entry = Filing(ticker=f.ticker, accession=f.accession, period_end=f.period_end,
                           url=f.download_url, corpus_version=VERSION)
            if stats:
                try:
                    source = read_source(f)
                    entry.passage_count = len(source["passages"])
                    entry.risk_count = sum(len(t["risks"]) for t in source["tree"]["topics"])
                except (OSError, ValueError, KeyError):
                    pass  # Preserve the manifest link when a parsed filing is unavailable.
            results.append(entry)
        return results

    @app.get("/evidence/{citation_id}", tags=["Filings"])
    def excerpt(citation_id: str, owner: str = Depends(identity)) -> Evidence:
        return evidence(citation_id)

    @app.post("/ask", tags=["Filings"])
    def ask(body: Ask, owner: str = Depends(identity)) -> Answers:
        """Use a topic-only question when passing two scopes. Answers keep separate citations."""
        return services.ask(owner, body)

    @app.post("/compare-years", status_code=202, tags=["Filings"])
    def compare(body: Comparison, owner: str = Depends(identity)) -> Run:
        """Queue an Item 1A comparison. Set limit to zero for offline analysis."""
        if body.focus:
            validate_input(body.focus)
        if body.limit:
            Settings.from_env()
        return jobs.enqueue(owner, lambda run_id: services.compare(run_id, body))

    @app.post("/research", status_code=201, tags=["Research"])
    def research(body: Research, owner: str = Depends(identity)) -> Run:
        """Persist a review without spending research quota. The run ID is its approval thread."""
        run = services.research_state(services.approvals(owner).submit(body))
        jobs.write(owner, run)
        return run

    def current(owner, run_id):
        run = jobs.read(owner, run_id)
        if run.review and run.review.expires_at <= datetime.now(timezone.utc):
            with jobs.mutex:
                run = jobs.read(owner, run_id)
                if run.status == "pending":
                    run = services.restore(owner, run_id)
                    jobs.write(owner, run)
        return run

    @app.post("/research/{run_id}/approve", tags=["Research"],
              responses={202: {"description": "Approved research queued"}})
    def decide(run_id: UUID, body: Decision, response: Response, owner: str = Depends(identity)) -> Run:
        """Send decision=reject to cancel immediately or approve to queue a live run."""
        uid = str(run_id)
        if current(owner, uid).status != "pending":
            raise Conflict
        if body.decision == "reject":
            with jobs.mutex:
                if jobs.read(owner, uid).status != "pending":
                    raise Conflict
                result = services.decide(owner, uid, body)
                jobs.write(owner, result)
                return result
        response.status_code = 202
        return jobs.enqueue(owner, lambda rid: services.decide(owner, rid, body), request_id=uid,
                            preflight=lambda: services.approvals(owner).preflight(uid, body.approval_digest))

    @app.get("/runs", tags=["Runs"])
    def recent(owner: str = Depends(identity)) -> list[RunSummary]:
        """Return up to 20 of this caller's most recently created jobs."""
        results = []
        for row in jobs.recent(owner):
            status = row["status"]
            if row["expires"] and datetime.fromisoformat(row["expires"]) <= datetime.now(timezone.utc):
                status = current(owner, row["id"]).status
            subject = ""
            if row["ticker"]:
                subject = f"{row['ticker']} FY{row['previous'][:4]}–{row['current_period'][:4]}"
            elif row["tasks"]:
                subject = " / ".join(t["query"] for t in json.loads(row["tasks"]))
            results.append(RunSummary(run_id=row["id"], kind=row["kind"],
                                      status=status, subject=subject))
        return results

    @app.get("/runs/{run_id}", tags=["Runs"])
    def status(run_id: UUID, owner: str = Depends(identity)) -> Run:
        return current(owner, str(run_id))

    @app.get("/runs/{run_id}/report", tags=["Runs"], response_class=Response,
             responses={200: {"content": {"text/markdown": {}}}})
    def download(run_id: UUID, owner: str = Depends(identity)):
        run = current(owner, str(run_id))
        if not run.report:
            raise Conflict
        if run.kind == "research":
            from filing_analyst.research.report import markdown
        else:
            from filing_analyst.comparison.report import markdown
        return Response(markdown(run.report), media_type="text/markdown",
                        headers={"Content-Disposition": f'attachment; filename="{run_id}.md"'})

    @app.get("/runs/{run_id}/events", tags=["Runs"], response_class=StreamingResponse,
             responses={200: {"content": {"text/event-stream": {}}}})
    async def events(run_id: UUID, owner: str = Depends(identity),
                     last_event_id: int = Header(0, ge=0, le=2**63 - 1)):
        """Replay status transitions and follow active work. No draft or prompt is streamed."""
        uid = str(run_id)
        await asyncio.to_thread(current, owner, uid)

        async def stream():
            cursor = last_event_id
            while True:
                rows = await asyncio.to_thread(jobs.events, owner, uid, cursor)
                for row in rows:
                    cursor = row["seq"]
                    yield f'id: {cursor}\nevent: status\ndata: {row["status"]}\n\n'
                if not rows or rows[-1]["status"] not in ("queued", "running"):
                    latest = await asyncio.to_thread(jobs.read, owner, uid)
                    if latest.status not in ("queued", "running"):
                        if not await asyncio.to_thread(jobs.events, owner, uid, cursor):
                            break
                await asyncio.sleep(0.25)
        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache"})
    return app


app = create_app()
