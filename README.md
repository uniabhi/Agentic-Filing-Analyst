# Agentic Filing Analyst

An evidence-backed Agentic AI system for analyzing SEC 10-K annual
filings, identifying changes in corporate risk disclosures, and
generating structured research reports with verifiable citations.

> Local portfolio demo · [Development benchmarks](docs/results.md) · Human evaluation pending

Open the [Streamlit dashboard](#phase-15--streamlit-dashboard) for a local
demo of side-by-side disclosures, source passages and research approvals.
See the [offline checks](#phase-16--automated-testing-and-continuous-integration)
to reproduce the test suite without API credentials.
For an isolated local deployment, follow the [Docker Compose guide](#phase-17--docker-compose-deployment).

## Local setup

From the repository root, use UV to create the Python 3.11 environment
and run the offline setup tests.

```powershell
uv sync --locked
uv run --locked pytest -q
```

Phase 0 requires no API keys or filing downloads. The package reads
`LOG_LEVEL` from the process environment and defaults to `INFO`.
The example environment file lists placeholders for later phases.

See the [master specification](docs/Filing_Change_Analyst_Master_Spec.pdf),
[build plan](docs/BUILD_PLAN.md), [decision log](docs/decisions.md)
and [filing manifest](data/filings.csv).

## Phase 1 · Acquire SEC filings

Copy `.env.example` to `.env` if you have no local settings yet. Set
`SEC_USER_AGENT` to your contact email, optionally prefixed by a project name
and a space. The default prefix is Agentic Filing Analyst. The downloader sends this header to SEC as described in
[EDGAR access guidance](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data).
An existing process environment setting takes priority.

```powershell
uv run --locked python -m filing_analyst.ingestion.download
uv run --locked python -m filing_analyst.ingestion.download --offline
```

The first command downloads missing primary HTML documents. The second
checks local files without network access. Expect four filings totaling
21,888,411 bytes. Run one downloader at a time. Each process starts at
most one request per second. For transient failures it retries twice.
If SEC refuses access, check the contact and pause before trying again.

Each `data/raw/<ticker>/<accession>/` directory contains HTML and a JSON
record with the manifest fields, UTC download time and SHA-256 digest.
On validation failure, inspect the affected file and its metadata.
Move the affected accession directory aside before downloading a fresh copy.
Never commit the local settings or raw cache.

## Phase 2 · Extract Item 1A risk factors

After downloading the snapshot, run the parser from the repository root.
It verifies the local cache and runs offline without model keys.

```powershell
uv run --locked python -m filing_analyst.ingestion.parse
uv run --locked pytest -q
```

Open `data/parsed/v1/review.md` to compare headings and first-paragraph
excerpts with the linked SEC sections. The parser also writes one JSON file
per filing under `data/parsed/v1/<ticker>/<accession>.json`. Generated files
stay local. Four integration tests skip when the corresponding raw HTML is
unavailable. Fixture tests run on a fresh checkout.

| Issuer | Period end | Topics | Risk headings | Body paragraphs including introduction |
|---|---|---:|---:|---:|
| Microsoft | 2025-06-30 | 7 | 23 | 80 |
| Microsoft | 2026-06-30 | 7 | 26 | 91 |
| Alphabet | 2024-12-31 | 5 | 28 | 116 |
| Alphabet | 2025-12-31 | 5 | 28 | 116 |

Each document stores its filing metadata, source digest, section URL, topic
tree and ordered passages. Topic and risk IDs resolve to heading passages.
Each risk lists its subheadings and body paragraphs in reading order.
The ID combines accession, parser version, Item and passage ordinal.
Offsets are zero-based Python character positions with an exclusive end
in the passage texts joined by one newline. They refer to normalized text.

These counts describe headings in the pinned filings. Determining whether
a risk is new, removed or reworded requires a separate comparison step.

## Phase 3 · LangChain and LiteLLM gateway

Run `uv sync --locked` after pulling this phase. The offline tests use
simulated providers and need no API keys. To check live model access,
set `GROQ_API_KEY` and `GOOGLE_API_KEY` in the existing local `.env`.
`GEMINI_API_KEY` is accepted if `GOOGLE_API_KEY` is unset.
See [.env.example](.env.example) for optional model overrides.

```powershell
uv run --locked pytest tests/test_gateway.py -q
uv run --locked python -m filing_analyst.llm.smoke
```

The second command makes two live calls using a synthetic sentence.
It consumes provider quota. Each model must issue a tool call that passes
strict Pydantic validation and matches the expected ticker and AI flag.
The check disables retry and fallback so that a failing model is visible.
No SEC filings are sent. The command exits with status 1 if either check fails.

| Task | Default deployment | On transient failure |
|---|---|---|
| Generator, router, tool | `groq/openai/gpt-oss-20b` | One bounded retry, then Gemini |
| Judge | `gemini/gemini-3.1-flash-lite` | One bounded retry, then report unavailability |

Use `Gateway(Settings.from_env())` once per process. Pass LangChain messages
to `invoke` for an AIMessage and usage or to `structured` with a Pydantic
class for a validated object and usage. Tool calls are returned for validation.
This layer does not execute external tools. Task roles select models only.
Retrieval and claim evaluation are later milestones.

Usage includes the selected model, attempts, fallback flag, elapsed milliseconds
and token counts reported on the successful response. Elapsed time includes
local processing and retry waits. The default 25-second timeout applies to
provider requests. Startup and local processing can increase total latency.
See [LangChain integration](https://docs.langchain.com/oss/python/integrations/chat/litellm)
and [LiteLLM routing](https://docs.litellm.ai/docs/router/learn/reliability).

## Phase 4 · Local semantic search

After Phase 2, build one FAISS index per filing. The first run needs the
pinned MiniLM model in the Hugging Face cache or an internet connection.
Cached runs work offline on CPU. No provider keys are used.

```powershell
uv sync --locked
uv run --locked python -m filing_analyst.retrieval.dense build
uv run --locked python -m filing_analyst.retrieval.dense search MSFT 2025 "What oversight is needed for agentic AI systems?" -k 3
uv run --locked python -m filing_analyst.retrieval.dense search GOOG 2025 "How does reduced advertising spending affect revenue?" -k 3
```

Each result shows cosine similarity, a Phase 2 citation ID and a verbatim
excerpt from the normalized filing. Scores measure similarity, not factual
confidence. Only load locally built indexes. Rerun the build after changes
to the parsed data, embedding model or chunking rules.

## Phase 5 · Ask one filing a question

Build the Phase 4 indexes and configure the Phase 3 credentials first.
This command uses a live provider and sends the question and up to five
public Item 1A excerpts. Avoid entering confidential information.

```powershell
uv run --locked python -m filing_analyst.rag.ask MSFT 2026 "What oversight may be required for autonomous agentic AI systems?"
uv run --locked python -m filing_analyst.rag.ask GOOG 2025 "How does reduced spending by advertisers affect revenue?"
uv run --locked pytest tests/test_rag.py -q
```

The JSON result contains claims, source quotes, citation IDs, normalized
section offsets, SEC section links, retrieval and generation timings and
gateway usage. Timings exclude loading the model and initializing clients.
Overlapping chunks in the same passage merge before prompting. Use
`-k 1` through `-k 5` to change the number of retrieved windows.

- `answered` means every quotation occurs in its selected excerpt. A quote
  match alone cannot establish that the claim follows from the quote.
- `insufficient_evidence` means the retrieved excerpts did not yield an
  answer. Information may occur elsewhere in the report.
- `invalid_citation` withholds the entire draft if any citation fails.
- `gateway_error` identifies an invocation or structured response failure.

## Phase 6 · Vectorless retrieval

Choose `--mode tree` to query a Phase 2 JSON filing without loading FAISS,
Sentence Transformers or a dense index. The default remains `--mode dense`.
Both modes use the Phase 3 gateway and Phase 5 citation checks.

```powershell
uv run --locked python -m filing_analyst.rag.ask MSFT 2026 "What oversight may be required for autonomous agentic AI systems?" --mode tree
uv run --locked python -m filing_analyst.rag.ask GOOG 2025 "How does reduced spending by advertisers affect revenue?" --mode tree
uv run --locked python -m filing_analyst.rag.ask MSFT 2026 "What oversight is described?" --mode tree --section-id "0001193125-26-323660:v1:1A:0068"
uv run --locked pytest tests/test_tree.py -q
```

The first two commands can each consume up to three logical LLM calls
plus gateway retries. The router sees a menu of topic and risk titles,
selects up to three branches, then ranks previews from those branches.
Only the final selected text reaches the answer prompt. The direct ID
example skips navigation and still uses the answer model. A passage ID
selects that exact passage. The Item root ID selects the introduction
and topic headings up to the window limit.

Both routes cap evidence at five windows and 1,000 word/punctuation
units. This is a shared text limit, not a provider token count.
The response includes navigation IDs, per-call model usage and timings.
`reported_tokens` sums available completed navigation and generation
calls. It excludes unreported failed attempts. Retrieval latency includes
navigation, while generation latency measures the final answer call.
Neither includes model initialization.

An invalid or empty selection stops retrieval. Inspect
`navigation.invalid_selection` to distinguish an invalid menu label from
an empty selection. No silent fallback to vector search occurs.

## Phase 7 · Automatic routing and thread memory

Run the Phase 2 parser and Phase 4 index build first. Set the Phase 3
credentials and run `uv sync --locked`. These commands use live providers.
Use the same thread ID for a follow-up and a new ID for a separate conversation.

```powershell
uv run --locked python -m filing_analyst.graph --thread review --stream "What oversight may be required for autonomous agentic AI systems at Microsoft in FY2026?"
uv run --locked python -m filing_analyst.graph --thread review --stream "What about FY2025?"
uv run --locked python -m filing_analyst.graph --thread separate "What about FY2025?"
uv run --locked python -m filing_analyst.graph --thread ads "In Alphabet FY2025 Item 1A, under Risks Specific to our Company, what happens if advertisers reduce spending?"
```

The CLI streams node names to stderr and prints the checked result as JSON
on stdout. The response includes the selected filing, standalone question,
routing reason, router usage, attempt summaries and final citations.
The first dense retrieval in each process includes loading the embedding model.
The following two commands work without provider keys.

```powershell
uv run --locked python -m filing_analyst.graph --mermaid
uv run --locked pytest tests/test_workflow.py -q
```

See the [generated LangGraph diagram](docs/workflow.md).
Use the Phase 5 and 6 commands to test a single retriever in isolation.
Automatic mode allows one alternate retrieval on insufficient evidence.
It never retries an invalid citation or a failed provider through the other tool.
Calls consume quota, including scope-aware routing and any second attempt.

This is a local single-user CLI. SQLite checkpoints under
`data/runtime/threads.sqlite` persist across runs and can contain questions,
retrieved text and answers. Keep the database private. Thread IDs separate
conversations within this workspace and provide no authentication.
Use explicit four-digit fiscal years. Two years for one issuer activate Phase 8.

## Phase 8 · Compare annual risk disclosures

Build both Phase 4 indexes before comparing consecutive fiscal years.
The default comparison command runs offline. It checks all risk pairs,
resolves identical text and flags ambiguous groups. It needs no API keys.

```powershell
uv run --locked python -m filing_analyst.comparison MSFT 2025 2026
uv run --locked python -m filing_analyst.comparison GOOG 2024 2025
uv run --locked pytest tests/test_comparison.py -q
```

For semantic review, configure both provider keys. Each example below sends
public disclosure sentences to the gateway. The CLI allows 0–10 new logical
calls per run. The graph allows two. Provider retries can increase API requests.

```powershell
uv run --locked python -m filing_analyst.comparison MSFT 2025 2026 --focus AI --limit 2
uv run --locked python -m filing_analyst.graph --thread annual --stream "Compare Alphabet FY2024 and FY2025 AI risk disclosures"
```

Open the JSON and Markdown files under `data/runtime/comparison/`.
Offline reports use a separate `-offline` suffix. Live reports refresh the
same issuer and period files. Rerun with a positive limit to reuse cached
verdicts and process more pairs. Focus terms prioritize rows in the full
inventory. A graph turn shows three rows and the local report path.

| Field | Interpretation |
|---|---|
| alignment | Pair, possible split or merge, ambiguous group or unmatched block |
| modified / unchanged | Proposed change in meaning or continuity. Exact text matches bypass the model. |
| added / removed | Candidate disclosure absence in the opposite Item 1A after a full scan. Requires review. |
| pending | Offline mode or call budget deferred model classification |
| unresolved | Check alignment, evidence, model error, numeric bounds or context size manually |
| partial | At least one pending or unresolved group remains |

Each heading appears once per side. One group may contain multiple headings.
Check both source excerpts before relying on a proposed interpretation.
The graph compares one issuer at a time. Performance tables, cross-company
comparisons and formal evaluation against human labels remain future work.

## Phase 9 · Guardrails and citation checks

Run a refusal without API credentials, then try a filing question with the
Phase 2 data and Phase 3 credentials.

```powershell
uv run --locked python -m filing_analyst.graph --thread safe-demo --stream "Should I buy MSFT stock in FY2026?"
uv run --locked python -m filing_analyst.graph --thread filing-demo --stream "In Alphabet FY2025 Item 1A, under Risks Specific to our Company, what happens if advertisers reduce spending?"
uv run --locked pytest -q tests/test_guardrails.py tests/test_comparison.py
```

The first command should print `prepare` and `clarify`, return `blocked`
and exit with code 1. The second should select tree retrieval. Inspect
`result.claims` for the source quote, SEC link, passage ID and offsets.

| Outcome | What happened |
|---|---|
| `blocked` | A policy check failed or the request ran out of attempts. Read the message before retrying. |
| `clarification` | Supply the missing scope or a question of 1 to 1,200 characters. |
| `invalid_citation` | At least one claim failed a citation, issuer, period or quantity check. The entire draft is withheld. |
| `insufficient_evidence` | No supported answer was returned after the available retrieval routes. |
| `unresolved` in a comparison row | The pair requires review. Unsafe model summaries are withheld even on cache hits. |

The graph screens questions before checkpointing. It detects common English
requests for trades, prompt overrides, contact details and credential formats.
Use a non-sensitive thread ID of 1–64 ASCII letters, digits, underscores or
dashes. Keep real secrets out of commands and questions. Your shell may retain
command history. Accepted turns and intermediate evidence remain in SQLite.
Existing checkpoints are unchanged.

Each graph turn allows two different read-only searches, five hits per search,
and eight provider attempts including retries and fallbacks. A retrieval has a
120-second cooperative deadline. The standalone comparison command allows up
to ten logical reviews and thirty provider attempts. These are local limits
per request. They do not enforce a shared daily quota.

The checks can miss unfamiliar phrasing or reject a valid historical reference.
Matching a number in a quote cannot establish the meaning or direction of a
change. Read the source before relying on an interpretation.

## Phase 10 · Retrieval and answer evaluation

The [development set](benchmarks/questions.jsonl) has 12 factual cases, three
unanswerable questions and three adversarial inputs. These provisional labels
were written against the four parsed filings before running the benchmark.
They still need independent human review. No held-out cases are included.

Run the local FAISS baseline after building the indexes and caching MiniLM.
The second command uses provider quota for both retrieval strategies,
generation and independent grading. Remove `--limit 2` for the full pilot.

```powershell
uv run --locked python -m filing_analyst.evaluation.runner
uv run --locked python -m filing_analyst.evaluation.runner --live --answers --limit 2
uv run --locked pytest -q tests/test_evaluation.py
```

Use `--live` alone to compare retrieval without generation or grading.
Reports in `data/runtime/evaluation/` are updated after each case and mode.
Check the saved row count against `planned_rows` before comparing modes.
These runs bypass graph routing and test the selected retrievers directly.
The runner checks adversarial inputs locally and never sends them to a model.

| Metric | Interpretation |
|---|---|
| Recall@5 | Fraction of required evidence groups found in the first five ranked chunks. Each group accepts any listed ID and verbatim span pair. |
| MRR | Mean reciprocal rank of the first matching chunk. Misses score zero. |
| Context precision and recall | Fraction of supplied windows matching a label and fraction of groups covered after merging and the 1,000-unit prompt cutoff. |
| Citation recall | Fraction of groups in the actual quotes on answered factual cases. |
| Answered, abstained, refused | Separate rates on factual, unanswerable and adversarial inputs respectively. |
| Faithfulness | Mean per-answer fraction of claims the judge considers supported by their own quotes. |
| Relevant and correct | Judge decisions on directness and coverage of the reference without unsupported additions. |

Each mean includes its denominator. Sparse labels can miss valid alternative
evidence. Check misses against the source before expanding accepted spans.
Retrieval failures score zero on factual retrieval metrics. Missing judge
scores stay missing. If Gemini generates a fallback answer and is also the
configured judge, the runner skips grading that answer. Judge decisions
are experimental until compared with independent human labels.

## Phase 11 · Observability

Run `uv sync --locked`. The default `FILING_TRACE=local` saves one JSON file
per request under `data/runtime/traces/`. Try a local refusal without LLM keys.

```powershell
$env:FILING_TRACE = "local"
$reply = uv run --locked python -m filing_analyst.graph --thread trace-demo "Should I buy MSFT?" | ConvertFrom-Json
Get-Content "data/runtime/traces/$($reply.trace_id).json" -Raw
Remove-Item Env:FILING_TRACE
```

The expected refusal exits with code 1. The CLI prints a trace ID even with
`FILING_TRACE=off`, which disables both storage and export. With the filing
data and LLM keys configured, try a complete graph turn.

```powershell
uv run --locked python -m filing_analyst.graph --thread trace-demo --stream "Alphabet FY2025 Item 1A: how could reduced advertising spending affect business?"
```

To opt into LangSmith, set `FILING_TRACE=langsmith` and
`LANGSMITH_API_KEY` in your private `.env`. The default project is
`agentic-filing-analyst`. Use `LANGSMITH_PROJECT` to change it. Keep
automatic LangChain tracing disabled. The exporter sends a batch of
metadata after analysis and retains the local file. For HTTP 403, verify
key access, the workspace ID for multi-workspace keys, and the regional
API endpoint in the [LangSmith tracing guide](https://docs.langchain.com/langsmith/trace-with-api).
The optional settings are `LANGSMITH_WORKSPACE_ID` and `LANGSMITH_ENDPOINT`.
Use only the official endpoint for your workspace. Check the project for
the returned trace ID to confirm delivery.

Graph traces show node order, retrieval, evidence IDs, status, model
attempts, fallback and reported token counts. Each evaluation row links
to a trace by ID. Experiment timestamps, case positions and scores are
trace metadata and outputs. This does not create a hosted evaluation dataset.
Inputs are empty. Raw prompts, drafts, quotes, thread IDs and error bodies
are excluded. Local checkpoints and evaluation reports still contain text.
Local trace files accumulate until removed.

## Phase 12 · Deep Agents and web research

Research is an explicit CLI workflow. Ordinary filing questions never call
Tavily. Start with `uv sync --locked`, the parsed filings and their FAISS
indexes. The preview works without credentials and makes no network calls.

```powershell
$review = uv run --locked python -m filing_analyst.research plan MSFT ai-infrastructure | ConvertFrom-Json
$review | ConvertTo-Json -Depth 8
```

Choose `MSFT`, `GOOG` or `both`. Topics are `ai-infrastructure`,
`cybersecurity` and `competition`. Review the periods, query, permitted hosts
and call limits. Each preview now saves a pending request. See Phase 13
below to approve or reject it. Use `--as-of YYYY-MM-DD` to change the
web cutoff from today's UTC date.

1. LangGraph schedules a filing specialist and, only with a usable pair,
   a web specialist. Deep Agents supplies the delegation tool and a
   temporary in-memory filesystem. No model receives shell or disk tools.
2. The filing specialist selects one matched risk per issuer and compares
   up to two topical sentences plus the heading on each side. Python
   verifies the returned citation IDs, URLs, offsets and verbatim quotes.
   Use the Phase 8 comparison command for the full risk inventory.
3. The web specialist uses Tavily for URL discovery. It fetches up to two
   pages from exact issuer hosts. Redirects, search snippets, missing dates
   and pages published after the cutoff cannot provide evidence. For
   Microsoft infrastructure research, a known investor release is also
   eligible within the same fetch limit. Issuer material is background
   and may repeat the SEC disclosure.
4. Inspect the Markdown and JSON files under `data/runtime/research/`.
   The publication cutoff applies to web pages only. Later edits to a page
   may exist. Check both filing periods and treat potential tension,
   missing sources and unranked pages as review items.

The run permits one search per issuer, eight total filing and network
operations, twelve model attempts including retries, an estimated 20,000
input-unit allowance and a cooperative 120-second deadline. Input is
reserved by UTF-8 byte length plus schema and message overhead. It is an
estimate. Cache hits can reduce model calls. The clock cannot forcibly
cancel an in-progress CPU operation.

Run `uv run --locked pytest -q tests/test_research.py` for offline tests.
See the [decision log](docs/decisions.md) for the live trial and its limits.

## Phase 13 · Human approval and restart recovery

The plan command pauses LangGraph with `interrupt()`. The SQLite checkpoint
survives closing the terminal. Each request has a unique ID and a digest
bound to that request, local owner, scope and expiry. You have 30 minutes
to decide. Waiting does not consume the research execution budget.

To find a saved request after restarting PowerShell, use the following
commands. Skip this step if you already have `$review` from Phase 12.

```powershell
uv run --locked python -m filing_analyst.research list
$requestId = Read-Host "Request ID"
$review = uv run --locked python -m filing_analyst.research status $requestId | ConvertFrom-Json
$review | ConvertTo-Json -Depth 8
```

For a pending request, choose **one** action. Rejection requires no
provider keys and performs no filing analysis or web search.

```powershell
uv run --locked python -m filing_analyst.research reject $review.request_id $review.approval_digest
```

Approval starts live research and can spend quota. Set the Phase 3 keys
and `TAVILY_API_KEY` in `.env` and prepare the indexes before approving.

```powershell
uv run --locked python -m filing_analyst.research approve $review.request_id $review.approval_digest
```

| Status | What to do |
|---|---|
| pending | Review the saved scope and choose a decision. |
| rejected or expired | Create a new plan if you want to proceed. |
| running | Another process may be active. Check status again after it exits. |
| complete or partial | Read the returned Markdown brief and adjacent JSON. |
| failed or interrupted | Check local files and provider usage before approving a fresh request. |

Use `status` after a crash. If the completed JSON was saved before the
final checkpoint, it can rebuild the Markdown without provider calls.
An interrupted live operation never restarts automatically. The old
`--approve` option has been removed. The local account identifier and
file locks are intended for a single machine. Protect the runtime directory.
Remote deployment requires authenticated ownership.

Run the offline approval and delegation tests with
`uv run --locked pytest -q tests/test_approval.py tests/test_research.py`.

## Phase 14 · FastAPI

Run the local server from the repository root in PowerShell.

```powershell
uv sync --locked
uv run --locked python -m filing_analyst.api
```

Open [Swagger UI](http://127.0.0.1:8000/docs) or fetch the
[OpenAPI schema](http://127.0.0.1:8000/openapi.json). Stop the server
with Ctrl+C. The launcher uses one Uvicorn worker on the loopback interface.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Check the process without opening models or indexes. |
| `GET /ready` | Validate model configuration, parsed filings and FAISS indexes locally. This does not test live credentials or embedding model downloads. |
| `GET /filings` | List the pinned periods, accessions, parser version and SEC URLs. |
| `GET /filings?stats=true` | Include heading and passage counts. Missing or invalid parsed files give null counts. |
| `GET /evidence/{citation_id}` | Read a cited passage with its section path, offsets and URL. |
| `POST /ask` | Ask a question, continue a thread or supply two independent issuer scopes. |
| `POST /compare-years` | Queue a comparison. Zero model reviews by default. |
| `POST /research` | Create a pending plan from issuer, topic and optional as_of date. |
| `POST /research/{run_id}/approve` | Send the reviewed approval_digest and a decision of approve or reject. |
| `GET /runs` | List this account's 20 newest runs without reports or approval digests. |
| `GET /runs/{run_id}` | Inspect status, pending review or final JSON report. |
| `GET /runs/{run_id}/events` | Follow status events. Reconnect with Last-Event-ID to skip prior transitions. |
| `GET /runs/{run_id}/report` | Download the completed or partial Markdown report. |

### Try an offline comparison

Use a second PowerShell window after building the Phase 4 indexes.

```powershell
$base = "http://127.0.0.1:8000"
Invoke-RestMethod "$base/filings"
$body = @{ticker="MSFT"; start=2025; end=2026; limit=0} | ConvertTo-Json
$job = Invoke-RestMethod "$base/compare-years" -Method Post -ContentType application/json -Body $body
$run = "$base/runs/$($job.run_id)"
curl.exe -N "$run/events"
$result = Invoke-RestMethod $run
$result.status
if ($result.report) { Invoke-RestMethod "$run/report" -OutFile "$env:TEMP/$($job.run_id).md" }
```

Offline alignment often returns `partial` because some changes need model
or human review. A positive `limit` spends provider quota. The event stream
closes on a pending or terminal state. Reopen it after approving research.

### Try a peer question in Swagger

This example uses the configured model providers. Put the issuer and year
in each scope and keep the question neutral. The API returns separate sets
of claims with their own SEC citations. For a single-company follow-up,
reuse the returned thread ID. Peer branches are isolated from the single
filing thread. Use `/compare-years` for annual changes.

```json
{
  "question": "What risks are disclosed about cloud infrastructure?",
  "scopes": [{"ticker":"MSFT","year":2025},{"ticker":"GOOG","year":2025}]
}
```

### Review research before spending quota

Post `{"issuer":"MSFT","topic":"ai-infrastructure"}` to `/research`.
Inspect `review.scope` and `review.expires_at`. To cancel, submit
`{"decision":"reject","approval_digest":"<paste the returned digest>"}`
to the decision endpoint for that same run. Use `approve` only when ready
to run the reviewed research. A queued response has HTTP status 202.
An invalid request returns 422. Duplicate or stale decisions return 409.
The API returns 429 when busy and 503 for unavailable dependencies during
preflight. A job that fails after acceptance reports its status via `/runs`.

### Local access and persistence

With no client keys, all local callers share a single account. For separate
owners set `FILING_API_KEYS` to comma-separated client secrets and restart.
Use Swagger's **Authorize** button or the `X-API-Key` header. Keep provider
keys separate. Changing a client key changes its owner namespace.

The API stores private SQLite data and research files under
`data/runtime/api/`. CLI requests use separate storage. One worker accepts
up to four active or waiting jobs and one synchronous question at a time.
Keep the server local. Public deployment still needs managed authentication,
HTTPS, request-size limits and spend quotas.

Run the offline tests with `uv run --locked pytest -q tests/test_api.py`.

## Phase 15 · Streamlit dashboard

Run `uv sync --locked` from the repository root. Use the Phase 1 and 2
steps to download and parse the four filings. Prepare the Phase 4 indexes
and configure model credentials before asking live questions.

Keep two PowerShell terminals open in the repository root.

**Terminal 1 — FastAPI**

```powershell
uv run --locked python -m filing_analyst.api
```

**Terminal 2 — Streamlit**

```powershell
uv run --locked streamlit run src/filing_analyst/ui/app.py
```

Open [Filing Analyst](http://127.0.0.1:8501) or inspect the
[API docs](http://127.0.0.1:8000/docs). Stop each service with Ctrl+C.
The dashboard uses the local API at `http://127.0.0.1:8000`. If you change
the API port, set `$env:FILING_API_URL` in terminal 2 before starting
Streamlit. Only point it at a trusted backend. The sidebar sends the
optional **API access → Client key** to that server. Leave this field
empty in local single-user mode. Never enter a provider key here.

### Demo without new model or search calls

1. **Overview** shows the filing library, counts and recent runs. The four
   parsed filings contain 105 risk headings and 548 passages. Counts include
   repeated disclosures. A dash indicates unavailable data.
2. In **Compare years**, choose Microsoft FY2025–26, leave maximum new
   model reviews at **0** and click **Compare filings**. The page checks
   job status every two seconds. A partial report still lets you filter
   groups, inspect evidence on both sides and download Markdown. Pending
   groups do not establish a change.
3. In **Research**, create a review plan. Inspect the dates, issuers, web
   sources, expiry and budget. Choose **Reject plan** for the offline demo.
   Approval requires both the confirmation checkbox and **Approve and start**.
4. **Run history** can reopen a pending decision or a saved report after
   a browser refresh. Use a full run ID for older results.
5. **Evaluation** displays the saved 12-question development pilot even if
   FastAPI is stopped. The chart measures retrieval on provisional labels.

**Ask filings** uses model quota. Select one issuer or include a peer.
For peer questions, omit years and company names from the question.
Each scope has its own conversation in the current Streamlit session.
Changing client keys clears the displayed history. Refreshing the browser
starts a fresh UI session. API checkpoints remain on disk.

Run `uv run --locked pytest -q tests/test_ui.py tests/test_api.py` for
offline dashboard and HTTP tests. The tests use a temporary database.

## Phase 16 · Automated testing and continuous integration

The [GitHub Actions workflow](.github/workflows/ci.yml) runs on pull
requests, pushes to `main` and manual dispatch. It uses Windows, Python
3.11 and UV with `uv.lock`. The install step needs access to package
registries. The test step requires no hosted providers, secrets, SEC
downloads or embedding model weights.

To reproduce the portable checks in PowerShell from the repository root,
run the following commands.

```powershell
uv sync --locked --group dev
uv run --offline --locked pytest -q -m "not local_corpus" --tb=short --cov --cov-report=term --cov-report=xml:test-results/coverage.xml --junitxml=test-results/junit.xml --cov-fail-under=80
```

CI requires passing tests and at least **80% combined statement and branch
coverage** across `src/filing_analyst`. The job retains JUnit and coverage
XML reports for seven days under `offline-test-reports`. Local reports
stay in the ignored `test-results/` directory. Code coverage measures test
execution. It does not establish answer quality or retrieval accuracy.

| Check | What it verifies |
|---|---|
| HTML to answer | Synthetic Item 1A HTML goes through parsing, real FAISS or tree retrieval, LangChain tools, LangGraph, FastAPI and citation lookup. Model responses and embeddings are deterministic test doubles. |
| Evidence integrity | Incorrect accession, invented or duplicate passage ID, text digest mismatch and shifted offsets stop evidence loading. |
| Research approval | Expired, rejected and already consumed requests cannot start new research. Filing evidence must resolve to the correct period and sentence. |
| Evaluation integrity | The tracked pilot matches the question file digest, issuer scopes, case and method pairs, and metrics recomputed from its rows. |
| Offline isolation | Pytest clears provider settings, ignores project dotenv values and blocks non-loopback Python DNS lookups and socket connections in the test process. |

### Local corpus checks

After completing Phases 1, 2 and 4, run these commands to check real
filings and then run the entire suite.

```powershell
uv run --offline --locked pytest -q -m local_corpus -rs
uv run --offline --locked pytest -q -rs
```

The local checks exercise the four SEC documents, tree leaves, alignment
coverage and benchmark evidence spans. A missing local artifact can cause
a skip. Review the reasons printed by `-rs`. CI explicitly deselects this
group so its result is independent of local downloads.

## Phase 17 · Docker Compose deployment

Use Docker Desktop in Linux container mode on x86-64. Run the commands
from the repository root. The multi-stage image uses Python 3.11, UV and
the CPU version of PyTorch. Building it does not require local Python,
a GPU or provider keys. The first build downloads the locked wheels.

### First launch

Copy `.env.example` to `.env` only if you have no existing configuration.
Set `SEC_USER_AGENT` for SEC downloads. Preparation reuses the verified
HTML cache at `data/raw/` and downloads missing filings. It parses Item 1A,
loads the pinned MiniLM revision and builds four FAISS indexes. Allow network
access for the first model download. Configure Groq and Google credentials
for model-backed requests and Tavily for approved web research.

```powershell
docker compose --profile setup config --quiet
docker compose build api
docker compose run --rm prepare
docker compose up -d --wait
docker compose ps
```

Open the [container dashboard](http://127.0.0.1:18501) and select **Compare
years** with zero new model reviews. The [API health check](http://127.0.0.1:18000/health)
checks the process. The authenticated `/ready` check also inspects provider
configuration and local indexes. It does not contact a model.

### Start an already prepared deployment

After restarting Docker Desktop, use `docker compose up -d --wait`.
The named volumes retain the model and indexes. To test the mounted
model and FAISS index directly, run a local semantic search.

```powershell
docker compose exec -T api python -m filing_analyst.retrieval.dense search MSFT 2025 "What are the risks of AI infrastructure?" -k 1
```

### Verify evidence and persistence

Run the included smoke check. It creates one offline Microsoft FY2025–26
comparison, verifies the filing references in both periods and downloads the
Markdown report. Paste the printed run ID at the PowerShell prompt.

```powershell
docker compose exec -T api python scripts/docker_smoke.py
$runId = Read-Host "Offline run ID"
docker compose down
docker compose up -d --wait
docker compose exec -T api python scripts/docker_smoke.py --run-id $runId
```

Rechecking an existing ID does not queue another job. A partial result is
expected when model reviews are disabled. To disable optional cloud tracing, set
`$env:FILING_TRACE = "off"` before starting the stack.

### Service boundaries and storage

| Service | Responsibility | Writable storage |
|---|---|---|
| `prepare` | One-off SEC acquisition, parsing and CPU indexing | Host raw cache and named volumes for parsed data, indexes and models |
| `api` | FastAPI, LangGraph, retrieval, approvals and reports | Named runtime volume for SQLite, reports and traces |
| `ui` | Streamlit client with no provider credentials | No persistent data volume |

The API mounts the parsed documents, indexes and model cache read-only.
The UI shares the API network namespace and reaches it over loopback. Both
host ports bind to 127.0.0.1. In single-user mode the UI can use protected
endpoints. In the tested keyless deployment, the dashboard could read
filings and the host received HTTP 403 on protected routes through the bridge.
For direct host API access set `FILING_API_KEYS` to a private client key,
recreate both containers and enter the key under **API access** in Streamlit
and **Authorize** in [Swagger](http://127.0.0.1:18000/docs). Never use an
LLM provider key for client access.

Override `FILING_DOCKER_UI_PORT` and `FILING_DOCKER_API_PORT` in the shell
if the defaults are occupied. Use `docker compose logs --tail 50 api ui` to
inspect a failure. Avoid sharing expanded Compose configuration or container
environment dumps because they can contain credentials.

Use `docker compose down` to stop the deployment and retain the volumes.
For a data refresh, stop the stack before rerunning preparation. After
changing code or dependencies, rebuild the image before starting again.
The Docker runtime history is separate from the native UV installation.
This deployment is designed for a local demo. Do not expose it publicly.

## Phase 18 · Performance and answer evaluation

FAISS retrieved the labeled evidence for **11 of 12** development questions.
The offline comparison covered **105 risk headings** across four filings.
See [results and failure analysis](docs/results.md) for the timing samples,
the missed Microsoft passage and a claim that cited a real but insufficient quote.

After parsing the filings, building the indexes and caching MiniLM, run the
following from the repository root. No provider keys are required.

```powershell
uv run --offline --locked python -m filing_analyst.evaluation.benchmark --repeats 5
uv run --offline --locked pytest -q tests/test_benchmark.py tests/test_evaluation.py tests/test_ui.py
```

Reports go to `data/runtime/evaluation/`. Add `--publish` to refresh the
local [performance snapshot](benchmarks/performance.json) used by Streamlit.
The flag writes a file in this checkout. It does not upload anything.
Rebuild the Docker image to display changed snapshots in the container.

For a **separate, optional live evaluation** with Groq and Gemini, see
[answer evaluation instructions](docs/results.md#answer-evaluation).

## Problem Statement

Corporate annual reports contain extensive risk disclosures that
require significant manual effort to analyze and compare across
multiple fiscal years.

This project aims to automate disclosure analysis using agentic
workflows, retrieval-augmented generation, structured tool calling,
and automated claim verification.

## Features

- Context-grounded question answering with source citations
- Year-over-year risk disclosure comparison
- FAISS-based semantic retrieval
- Hierarchical Vectorless RAG
- Multi-agent deep research
- Web search integration
- Human-in-the-loop research approval
- Input and output guardrails
- Automated claim verification
- LLM-as-a-Judge evaluation
- Multi-provider LLM routing and fallback
- Agent tracing and observability
- REST API and interactive dashboard

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| LLM Framework | LangChain |
| Agent Orchestration | LangGraph |
| Deep Research | Deep Agents |
| LLM Providers | Groq, Google Gemini |
| LLM Gateway | LiteLLM |
| Vector Database | FAISS |
| Embeddings | Hugging Face Sentence Transformers |
| Vectorless Retrieval | Hierarchical Document Indexing |
| Data Validation | Pydantic |
| Memory and Persistence | SQLite |
| Evaluation | Evidence span metrics, citation validation, independent LLM judge |
| Observability | LangSmith |
| Backend | FastAPI |
| Frontend | Streamlit |
| Testing | Pytest |
| Containerization | Docker |
| CI/CD | GitHub Actions |
| Dependency Management | UV |

## Dataset

The project uses publicly available SEC EDGAR 10-K annual filings.

Initial dataset:

| Company | Fiscal Years |
|---|---|
| Microsoft | 2025, 2026 |
| Alphabet | 2024, 2025 |

Additional companies will be incorporated after validating the
initial implementation.

## Development Roadmap

- [x] Project setup and configuration
- [x] SEC filing download and offline integrity checks
- [x] Item 1A HTML parsing, hierarchical risk extraction and citation IDs
- [x] LangChain and LiteLLM gateway with typed responses, retries and provider fallback
- [x] Local MiniLM embeddings and FAISS retrieval
- [x] Context assembly and cited single-filing RAG answers
- [x] Vectorless RAG with bounded tree navigation and cited answers
- [x] LangGraph single-filing routing, checkpoints and follow-up questions
- [x] Year-over-year Item 1A comparison engine with bounded semantic review
- [x] LangChain middleware, request guardrails and deterministic claim checks
- [x] Development benchmark and independent LLM judge for single-filing answers
- [ ] Human review, judge calibration, comparison labels and held-out evaluation
- [x] Local observability and optional LangSmith trace exporter
- [x] Verify cloud ingestion and readback with workspace access
- [x] Scoped Deep Agents delegation and dated issuer web research
- [x] Persistent human approval, rejection, expiry and restart recovery
- [x] FastAPI, Swagger UI, approval routes, queued runs and progress events
- [x] Streamlit dashboard
- [x] Offline automated tests, citation regressions and GitHub Actions workflow
- [x] Local CPU deployment with Docker Compose and persistent run history
- [x] CPU retrieval and comparison benchmarks, saved answer audit and dashboard

## Evaluation Metrics

The [development report](docs/results.md) covers retrieval, latency, comparison
coverage and a small generation pilot. Risk classification F1, routing accuracy
and human-supported claim rates require further labeling.

The [retrieval pilot](benchmarks/retrieval_pilot.json) records 12 factual
development questions with one labeled evidence group each.

| Method | Recall@5 | MRR | Context precision | Context recall |
|---|---:|---:|---:|---:|
| FAISS | 11/12 | 0.917 | 0.200 | 0.917 |
| Tree navigation | 6/12 | 0.500 | 0.458 | 0.500 |

Both missed dev11. The tree also missed dev01, dev02, dev03 and dev05.
On dev12 Groq rate-limited the request and Gemini was unavailable. This
counts as a miss. Gemini handled nine of 22 successful navigation calls.
Tree retrieval returned fewer windows, which affects precision. These
results describe this development run only. See the decision log for
the separate two-question generation and judge trial.

## Disclaimer

This project is intended for educational and research purposes.
It does not provide investment advice or financial recommendations.

## License

MIT License
