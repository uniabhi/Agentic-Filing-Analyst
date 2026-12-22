# Filing Change Analyst
## An evidence-backed comparison of annual risk disclosures

**Decision** — Proceed with a revised version of Filing Change and Risk Analyst. The first product is a two-period review of Item 1A. A reviewer should be able to open both source passages and disagree with a classification. That is the feature to demonstrate first.

### 1. Product and hiring case

Analysts, corporate strategy teams and research associates reread long annual reports to find what changed. A renamed heading can look like a new risk. A short addition buried in a familiar paragraph can be missed. Give the reviewer a compact list of candidate changes, their source passages, and a separate queue of uncertain matches. Measure how often the list misses a real change or asserts one incorrectly. Never infer that a business risk disappeared because the wording disappeared.

| Candidate | Business use | Agent decisions | Public data | Complexity / solo feasibility | Production work | Resume / interview value | Skill fit |
|---|---|---|---|---|---|---|---|
| Filing Change Analyst | Annual disclosure review | Align, investigate gaps, verify | SEC 10-K HTML | Medium-high / high with two issuers | Versioning, evidence, recovery | High / high, visible errors and measurable comparisons | Excellent |
| Dependency migration planner | Help maintainers upgrade a Python package | Inspect pinned dependencies, navigate guides, propose checks | [Django release notes](https://docs.djangoproject.com/en/stable/releases/) and public example projects | High / medium, validating fixes takes work | Reproducible environments, compatibility tests | High / high, particularly for developer tools | Excellent |
| Product recall investigator | Find relevant notices and summarize affected models | Resolve product names, verify dates and model lists | [CPSC recalls](https://www.cpsc.gov/Recalls) | Medium / high | Deduplication, freshness, conservative matching | Good / high, clear retrieval tradeoffs | Good, short notices give tree retrieval little work |
| Public procurement requirements reviewer | Identify missing bid documents | Extract obligations, reconcile amendments, escalate conflicts | [SAM.gov opportunities](https://sam.gov/opportunities) with public text attachments | High / medium-low, inconsistent attachments | Auditability, document precedence | High / high, harder to label | Excellent if text is available |

These are design judgments. The filing project wins because the same small corpus supports semantic search, hierarchical reading and a difficult longitudinal comparison. The migration planner is the strongest alternative if you prefer developer tooling.

**Reading guide** — Pages 2–3 cover design decisions and data. Pages 4–6 define the application, retrieval algorithms and agent workflow. Pages 7–8 specify controls and interfaces. Pages 9–11 cover evaluation, delivery and interviews.

**Release goal** — A reviewer can compare two filings, verify every reported change against source text and reproduce the benchmark locally. Treat this as a proposed design until the implementation passes its tests.

### 2. Review of the supplied four-page specification

| PDF section | Keep | Revision before implementation |
|---|---|---|
| 0–2 | Phase gates, decision log, no invented metrics | Freeze a dated dataset. Resolve “last year” separately for each issuer. Start with risk disclosures. Add performance analysis only after numerical tests. |
| 3–4 | Graph orchestration, typed tools, one gateway | Stream progress only. Release generated claims after verification. A judge for every intermediate step will consume free quotas. |
| 5–6 | Shared parsing and two retrieval paths | Test table-of-contents duplicates and inline XBRL. Partition before nearest-neighbour search. Evaluate using stable source spans independent of chunk boundaries. |
| 7 | Semantic matching and tuning on development labels | One-to-one pairing fails on splits, merges and moved material. Unmatched means unresolved until the opposite section is checked. |
| 8–10 | Budget, approval, independent judge, citations | Make a missing judge explicit. Validate scope, units and time, not just whether a number appears. |
| 11–12 | API, manual labels and ablations | Start API and tests early. Separate alignment quality from change classification. Keep a frozen holdout. |
| 13–14 | Reproducibility, demo, real results | Replace “reasonably” with a written release test. A recorded demo and local Docker run are sufficient if public quotas are unreliable. |

**What you already have** — Based on your description, reuse loader interfaces, embedding batches, FAISS persistence and query assembly from RAG-KN. Its source was not in this workspace. Check compatibility before copying. Replace pickle metadata with SQLite or JSONL and rebuild the index after changing normalization or chunking.

**Studied, now demonstrate** — Typed LangChain tools, branching and checkpointed LangGraph flows, tree retrieval, middleware, Deep Agents, model routing, tracing and a calibrated judge. Your course coverage is preparation, not evidence that these features already work.

**New engineering work** — Reliable HTML segmentation, period-aware evidence, split/merge handling, benchmark annotation, provider compatibility, replay-safe approval and failure recovery. Write one short decision record for each significant tradeoff.

**Instructions for the coding agent**

Read the whole specification before coding. Build one phase at a time. At each phase boundary, run the relevant tests, show actual results, document decisions in docs/decisions.md and wait for owner approval before starting the next phase.

Check current official library documentation and model availability before integration. Pin tested versions in uv.lock. Store keys locally in .env and provide placeholders only in .env.example. Never invent data, citations, labels, scores or test outcomes. If a dependency or quota prevents a requirement, explain the tradeoff and propose a replacement before changing scope.

### 3. Data contract

Use the public SEC EDGAR annual reports in [filings.csv](../data/filings.csv). This snapshot selects two consecutive fiscal periods per issuer as of 13 December 2026. Each HTML link downloads the primary document. Each size links to the SEC filing detail page.

| Issuer | Period end YYYYMMDD | Direct source | Bytes |
|---|---|---|---:|
| MSFT | 20250630 | [10-K HTML](https://www.sec.gov/Archives/edgar/data/789019/000095017025100235/msft-20250630.htm) | [8158067](https://www.sec.gov/Archives/edgar/data/789019/000095017025100235/0000950170-25-100235-index.htm) |
| MSFT | 20260630 | [10-K HTML](https://www.sec.gov/Archives/edgar/data/789019/000119312526323660/msft-20260630.htm) | [8585501](https://www.sec.gov/Archives/edgar/data/789019/000119312526323660/0001193125-26-323660-index.htm) |
| GOOG | 20241231 | [10-K HTML](https://www.sec.gov/Archives/edgar/data/1652044/000165204425000014/goog-20241231.htm) | [2528344](https://www.sec.gov/Archives/edgar/data/1652044/000165204425000014/0001652044-25-000014-index.htm) |
| GOOG | 20251231 | [10-K HTML](https://www.sec.gov/Archives/edgar/data/1652044/000165204426000018/goog-20251231.htm) | [2616499](https://www.sec.gov/Archives/edgar/data/1652044/000165204426000018/0001652044-26-000018-index.htm) |

Total 21,888,411 bytes (21.89 MB decimal) of primary HTML with inline XBRL, excluding exhibits, model downloads and indexes. No paid dataset or GPU required. Microsoft ends in June and Alphabet in December. Use FY2025 for a common year label and still show both end dates. For latest-to-latest, display both ranges. Use filing dates for “known by” questions. Never silently substitute an unavailable period.

1. Read CIK as text. Record accession, form, filing date from the index, period end, download time, URL, SHA-256 and parser version. Use an identifying User-Agent with contact, cache downloads, start at one request per second and back off on errors per [SEC access guidance](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data). Exclude amendments from v1 and disclose that choice.
2. Parse with BeautifulSoup and lxml. Remove scripts, styles, hidden facts and repeated page furniture while preserving visible inline text. Find the substantive Item 1A using anchors, following paragraphs and the next Item boundary. Reject contents-only extractions. Inspect first and last paragraphs, headings and risk counts in all four files. Fail closed on missing boundaries.
3. Save a hierarchy of issuer → accession → Item → topic → risk → paragraph. Preserve source anchors where available, normalized text offsets, exact excerpts, section paths and paragraph hashes. Use accession + parser version + paragraph ordinal as the evidence ID. Keep a mapping from each retrieval chunk to its source spans. Link to the document with an excerpt if a deep link is unreliable.
4. Index Item 1A first. Add Items 1 and 7 for business context, then 7A and selected Item 8 tables. Represent table cells with row name, period, currency, scale, sign and source. Skip unreadable tables and image-only content. No OCR.
5. Keep the snapshot immutable. Build new versions alongside it and publish only after checks pass. Invalidate cached answers when evidence, prompt, model or parser changes.

### 4. User contract and system design

- **Ask** returns a short answer, cited excerpts, source links and coverage limits. Follow-ups inherit only unambiguous scope.
- **Compare years** returns a filterable list of old/new excerpts, change label, explanation, match type and review flag. Allow users to inspect uncertain cases.
- **Compare companies** runs the same question independently per issuer and assembles a side-by-side table with period headers. Missing evidence stays blank with a reason.
- **Research** presents a scoped plan and maximum spend in calls. After approval it produces a downloadable Markdown brief with separate filing findings and dated external context.
- **Abstain** distinguishes ambiguous scope, unavailable filings, insufficient evidence, unsupported advice requests and temporary provider failure.

```mermaid
flowchart TD
  SEC[SEC HTML] --> P[Offline parser and manifest]
  P --> S[SQLite evidence and tree]
  P --> F[FAISS partitions]
  UI[Streamlit or Swagger] --> API[FastAPI]
  API --> G[Scope checks and LangGraph router]
  G --> Q[Ask or compare peers]
  G --> D[Full Item 1A alignment]
  G --> A[Plan and approval interrupt]
  A --> R[Deep Agents research]
  R --> W[Read-only web search]
  R --> Q
  R --> D
  Q --> F
  Q --> S
  D --> S
  D --> F
  F --> E[Evidence bundle]
  S --> E
  W --> E
  E --> C[Draft and deterministic checks]
  C --> J[Claim judge]
  J -->|repair within budget| C
  J -->|finish| O[Validated answer or abstention]
```

Shared services omitted from the diagram for readability. All chat calls use the gateway. All stages emit redacted trace events. SQLite stores checkpoints separately from evidence. The diagram shows data dependencies. The graph waits for all required branches before drafting.

| Component | Responsibility |
|---|---|
| Python 3.11, uv, Pydantic, pydantic-settings | Locked environment, validated settings and API/tool contracts |
| HTTPX, BeautifulSoup, lxml | Reproducible downloads and HTML parsing |
| Sentence Transformers, NumPy, faiss-cpu | Local semantic search and risk candidate generation |
| SQLite, JSON | Paragraphs, trees, immutable manifests, checkpoints, preferences and run status |
| LangChain, LangGraph, SQLite checkpointer | Model adapters, tools, middleware, explicit branching, interrupts and resume |
| Deep Agents | Delegated research with a bounded plan and private notes |
| LiteLLM Router, Groq, Gemini | One provider interface with measured failures and fallback |
| Web search adapter, optional MCP | Dated external context via a restricted tool |
| FastAPI, Uvicorn, optional Streamlit | API, progress events and comparison UI |
| LangSmith, pytest, optional RAGAS | Tracing, experiments, regression tests and secondary evaluation |
| Docker Compose, GitHub Actions | Reproducible local demo and offline CI |

### 5. Retrieval and comparison algorithms

**Dense baseline.** Start with local [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Use its own tokenizer, target 180–220 wordpieces including heading and reserve room for special tokens. Assert inputs fit the model's 256 wordpiece limit. Overlap about 30 tokens within a risk only. Normalize both documents and queries, use 384-dimensional IndexFlatIP for cosine similarity. Build a small index per accession and Item. Retrieve five candidates per requested scope and deduplicate overlapping spans. Compare with your existing L2 baseline only under consistent normalization. Never filter global top five after search.

**Vectorless path.** Store headings, deterministic lead sentences and child IDs. Direct Item lookups skip the LLM. Otherwise give the model only the allowed heading menu, ask for up to three child IDs, validate membership, then load those sections and descend once more if necessary. If headings are weak, expose paragraph ranges with first sentences. Log the path and return insufficient coverage on invalid selection. No embedding call or FAISS access in this mode. This is a custom tree navigator inspired by PageIndex. Claim PageIndex experience only if you use that library.

**Routing.** Explicit Item or section requests use the tree. Paraphrased questions use dense search. Requests for all changes use exhaustive comparison. On sparse evidence try the alternate retriever once in automatic mode only. Keep isolated benchmark modes pure. Test BM25 plus reciprocal rank fusion after establishing baselines. Defer reranking until errors justify it.

**The main algorithm**

1. Extract every risk block in each Item 1A. Keep heading and paragraph order. Embed short paragraphs individually to avoid truncating long blocks. Cache per filing.
2. Resolve exact normalized duplicates first, preserving negation, dates and numbers. Generate top three candidates in both directions using paragraph similarity and heading terms. Take their union. Use development labels to tune thresholds.
3. Match straightforward pairs. For ambiguous groups, inspect adjacent paragraphs and allow one-to-many or many-to-one links. Keep alignment type separate from semantic change. A heading change alone is weak evidence.
4. Compare paired text for changes in actor, exposure, cause, impact, scope or mitigation. Require the model to quote the distinguishing clauses. Rewording without a substantive difference is unchanged. Record uncertain cases for review.
5. For unmatched blocks search the entire opposing Item by terms and semantic candidates, including other headings. If coverage is incomplete or similarity is ambiguous, return unresolved. Otherwise label **added disclosure** or **no longer found in Item 1A** within the scoped comparison. These are statements about text. Never fabricate a citation for an absent passage. Attach the existing side and a coverage record with accession, Item, blocks checked and method.
6. Compute once per filing pair, cache validated rows and answer follow-ups from those rows. Cap model work per batch, checkpoint unfinished groups and flag partial reports. A top-five search cannot support a claim of exhaustive coverage.

Example response fields

```text
ChangeRow(status, alignment, summary, old_span_ids[], new_span_ids[],
          distinguishing_quotes[], coverage_id?, review_required)
Claim(text, evidence_ids[], calculation_id?, source_type, verdict)
Report(periods[], claims[], changes[], missing_scopes[], verification, run_id)
```

**First demonstration.** Ask whether Microsoft first discussed autonomous agentic AI in FY2026. Both [FY2025](https://www.sec.gov/Archives/edgar/data/789019/000095017025100235/msft-20250630.htm) and [FY2026](https://www.sec.gov/Archives/edgar/data/789019/000119312526323660/msft-20260630.htm) discuss it. The correct response rejects the premise, shows both passages and separately examines any wording change. This verifies prior mention only. It does not label the entire risk unchanged.

### 6. Graph, agents and tools

Use a TypedDict for internal state and Pydantic at boundaries. Store references to large evidence and notes, not full filings in checkpoints.

```text
RunState
  request_id, thread_id, owner_id, question, messages [add_messages]
  route, issuers[], periods[], items[], as_of, corpus_version
  plan, plan_hash, approval, remaining_calls, deadline
  evidence_by_id [merge by ID], coverage[], changes[], draft, claims[]
  verdicts[], repair_count, retrieval_count, errors[], status, trace_id

START → validate → resolve_scope → route
  invalid → refusal → END
  ambiguous → clarification → END
  ask → dense | tree → coverage_check
  peer_compare → per_issuer_retrieve → join → coverage_check
  year_compare → load_all_blocks → align → classify → coverage_check
  research → plan → interrupt → reject: END | approve: delegate → join
coverage_check / research join → evidence_bundle
  missing → alternate_once if allowed → partial answer or abstain
  sufficient → draft → schema_and_numbers → judge → output_filter → END
  failed checks → targeted_revision → recheck, at most twice
  exhausted → remove failed claims → revalidate or abstain → END
```

Use replacement for drafts and counters. Merge parallel evidence by stable ID. Reset request-local evidence on a follow-up. Enforce a global budget across graph and subagents. Use ToolNode and tools_condition only in the tool-selection loop. Ordinary Python handles parsing, joins, arithmetic and eligibility checks.

**Deep research example** — “Compare AI infrastructure risks at Microsoft and Alphabet, check how each changed, then find dated external context for one difference.” The planner writes tasks, sources and limits. Interrupt before delegation. Persist plan hash and approved scope. Resume the same thread only after checking owner, pending status and hash. Reject expired, changed or duplicate approvals. Keep pre-interrupt actions idempotent. See [LangGraph interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts).

- The coordinator uses Deep Agents planning and a run-scoped virtual filesystem for short notes and source IDs. Disable shell, unrestricted filesystem and unneeded tools. Inspect the effective tool list in tests.
- A filing specialist reuses the comparison service and returns paired evidence per issuer. A web specialist searches only for context and returns dated URLs and excerpts. The coordinator reconciles disagreement and produces a structured brief. The outer graph owns final verification. See [Deep Agents subagents](https://docs.langchain.com/oss/python/deepagents/subagents).
- Start with two specialists, one delegation level, eight external tool calls, twelve chat calls including verification, a 20,000 cumulative input-token cap and a 120-second active deadline. Treat these as initial settings to profile. Pause the clock during approval. Use cached comparisons. Return partial results on exhaustion. A simple filing question never starts Deep Agents.

| Typed LangChain tool | Parameters | Enforced result |
|---|---|---|
| search_filing | accession, item, query, k | Scoped evidence IDs and scores |
| list_sections / read_section | accession, node_id | Allowed children or bounded excerpts |
| compare_risks | issuer, old_period, new_period | Cached rows, coverage and pending groups |
| calculate_delta | old_cell_id, new_cell_id, operation | Decimal result, operands, units, formula, undefined for zero base |
| search_web | query, domains, as_of, limit | Source title, URL, published date if known, access time, excerpt |

Implement read-only tool services first. Bind with @tool and typed arguments. Inject authorized scope server-side. Reject unknown IDs and out-of-scope results. Expose only search_web through a local stdio MCP server as a later integration. Start with a search adapter over a locally indexed snapshot of real public issuer news pages for offline tests. For the final live requirement wire a real search provider such as Tavily with a configurable key and quota. Check account availability before depending on it. A replay fixture alone does not count as live search. Keep official issuer and SEC domains on an allowlist. Do not use search snippets alone to verify claims. Fetch approved pages, check redirects, and exclude undated material from historical claims.

### 7. Controls and reliability

**Memory.** SQLite LangGraph checkpoints hold recent messages and the last confirmed issuer and period per thread. Store preferences such as output format and default company separately by user, with explicit opt-in and deletion. Never treat past responses as evidence. Clear inherited filters when users change companies. For local single-user mode bind to localhost. Require authenticated ownership checks before sharing online.

**Middleware.** Before model calls validate length, scope, budget and allowed tasks. Ask for clarification on missing fiscal periods. Decline trading recommendations. Treat all retrieved text as data. Ignore embedded instructions and restrict tools independently of prompt wording. Around tools enforce argument schemas, read-only scope, size limits, timeout and deduplication. After generation validate every citation against retrieved spans, exact quotes, issuer, period and source type. Validate numerical derivations using original cell IDs and units. Reject invented IDs even if they exist in another run. Never let web evidence establish what a filing said. Output uncertainty and a research-only notice.

**Gateway.** Use one in-process [LiteLLM Router](https://docs.litellm.ai/docs/router/learn/reliability) behind a LangChain-compatible chat adapter. Route all calls, including tree selection, subagents and judge, through it. Configure GROQ_API_KEY, GEMINI_API_KEY, ROUTER_MODEL, GENERATOR_MODEL, TOOL_MODEL, JUDGE_MODEL and FALLBACK_MODEL via environment. Use your Groq GPT-OSS-20B deployment if enabled and compatible. Try Gemini for an independent judge and fallback. Select exact model IDs from your accounts and smoke-test structured output and tool calling before locking versions. No OpenAI key required by design.

Use one retry layer. On timeout, 429 or transient server error, respect Retry-After if within budget, retry once with jitter, then use a compatible alternate. Fail fast on bad input or credentials. Log the actual model, fallback cause and attempts. If both fail, offer retrieved passages with a clear status. If the judge fails, return source excerpts only in verified mode. Mark same-model judging separately. Cache only successful results by tenant, scope, corpus hash, prompt version, model and parameters. Never count a cache hit as fresh model latency.

**Observability.** Use one LangSmith trace per request with child spans for routing, retrieval, alignment, tool calls, approval, generation, judge and repair. Record run ID, route, model, source IDs, token counts, elapsed time, errors, retries, coverage and abstention reason. Redact credentials, user identifiers and sensitive queries. Enable full prompt inspection only on sanitized examples. Link experiment rows to traces. Keep local structured logs if tracing is disabled. See [LangSmith evaluation types](https://docs.langchain.com/langsmith/evaluation-types).

### 8. API and repository

| Endpoint | Contract |
|---|---|
| GET /health and GET /ready | Process health and index/config readiness |
| GET /filings | Available issuers, periods, Items and corpus version |
| POST /ask | Question, optional thread and scope → cited answer or clarification, including peer comparisons |
| POST /compare-years | Issuer and ordered periods → run ID or cached report |
| POST /research | Question and scope → plan, hash, thread ID and pending run ID |
| POST /research/{id}/approve | Decision and hash → resume once or cancel |
| GET /runs/{id} and GET /runs/{id}/events | Status, verified report and server-sent progress events |
| GET /evidence/{id} | Scoped excerpt, section path and public URL |
| DELETE /threads/{id} | Clear owned conversation state |

Use 202 for queued work, 422 for invalid periods, 409 for stale approval, 429 for exhausted client quota and 503 for unavailable dependencies. Persist run status before accepting work. In the local demo use one process with a bounded queue. Mark interrupted jobs recoverable on restart. Avoid multiple workers until persistence and concurrency are tested.

```text
filing-change-analyst/
  pyproject.toml  uv.lock  .env.example  .gitignore  README.md  LICENSE
  Dockerfile  compose.yaml  .dockerignore  .github/workflows/ci.yml
  data/
    filings.csv  raw/  parsed/  indexes/  runtime/
  benchmarks/
    questions.jsonl  alignments.jsonl  judge_labels.jsonl  splits.json  rubric.md
  src/filing_analyst/
    __init__.py  config.py  cli.py  schemas.py
    ingestion/      download.py  parse.py  sections.py  tables.py  manifest.py
    retrieval/      chunk.py  embed.py  dense.py  tree.py  evidence.py
    comparison/     blocks.py  align.py  classify.py  coverage.py
    llm/            gateway.py  capabilities.py  prompts/
    graph/          state.py  nodes.py  routes.py  build.py
    agents/         coordinator.py  filings.py  web.py
    tools/          registry.py  calculator.py  search.py  mcp_server.py
    guardrails/     middleware.py  inputs.py  citations.py  numbers.py
    memory/         checkpoints.py  preferences.py  runs.py
    evaluation/     runner.py  retrieval.py  changes.py  judge.py  metrics.py
    observability/  traces.py  logging.py
    api/            main.py  dependencies.py  routes.py  events.py
  ui/streamlit_app.py
  tests/fixtures/  tests/unit/  tests/integration/  tests/e2e/
  docs/architecture.md  docs/decisions.md  docs/data-card.md  docs/results.md
  reports/  demo/
```

Create modules as phases need them. Commit the manifest, small fixtures, labels, prompts and aggregate results. Ignore keys, raw downloads, generated indexes, checkpoints and unredacted traces.

### 9. Benchmark and release tests

Create 50 human-reviewed questions as proposed. Use 30 development and 20 held-out examples. Allocate 12/8 factual, 6/4 comparison, 6/4 multi-step, 3/2 unanswerable and 3/2 adversarial. Group paraphrases and related risk families before splitting to prevent leakage. Keep the autonomous-agent demo in development. Add 40 manually reviewed alignment groups, for example 24 development and 16 test, sampling straightforward and hard cases including unmatched, moved, split and merged blocks. Report actual class counts. If a class is absent, report it as untested. The sample is a pilot. Add an unseen issuer later to test generalization.

Write gold evidence before looking at model outputs. Record question ID, scope, category, acceptable routes, atomic reference facts, required evidence groups with alternative acceptable spans, answerability and split. For changes store old and new block ID sets, alignment type, status, rationale and reviewer. The model may propose candidates. Read both full sections yourself to identify missed candidates. Recheck a sample after a delay and document disagreements.

| Layer | Measurement |
|---|---|
| Parsing | Correct section boundaries and missing blocks per accession, checked by hand |
| Retrieval | Recall@5 = required evidence groups hit in five results / all required groups. MRR = mean reciprocal rank of first relevant result. Also report both-period hit rate and context precision. |
| Routing | Correct acceptable route and exact scope, with confusion matrix |
| Matching | Gold old/new links recovered before classification, false matches and split/merge misses |
| Change detection | Per-class precision, recall, macro-F1, false additions, unresolved rate and coverage. Report end-to-end errors as well as classification on gold pairs. |
| Generation | Supported claims / all claims, required facts covered / gold facts, correct citations / cited claims, numeric accuracy and answer relevance |
| Refusal | Correct refusals on unanswerable cases and false refusals on answerable ones. Report counts separately for adversarial tests. |
| Operations | p50/p95 latency by route, model calls, tokens, quota errors, fallback recovery, cache hits, tool success and estimated cost where pricing is known |

For retrieval compare FAISS, tree and automatic routing on identical questions and gold spans. Convert tree results to ranked passage windows. Cap all methods at five windows and the same total evidence tokens. Hold the generator and prompt fixed. Evaluate exhaustive reports separately. Save run configuration, commit, corpus hash, models and raw counts. Disable web for reproducible filing tests. Separate live and replay runs.

**Judge protocol.** Batch atomic claims with only their cited evidence. Require supported, partial or unsupported plus an evidence ID and short rationale. Score relevance and completeness separately against the question and reference facts offline. Manually label a balanced sample of about 30 claims including wrong-year, wrong-issuer and overstatement examples. Compare human and judge verdicts with a confusion matrix, raw agreement and false-support rate. Tune on development only. Compare identical drafts with repair disabled and enabled. Report if repair improves support by deleting useful facts. Optionally use RAGAS for a second view through configured providers. Never use the judge as the only ground truth.

**Proposed release gates, not results** — Inspect all four Item boundaries. All deterministic fixtures must pass. No fabricated ID, wrong-period evidence, pre-approval web call or duplicate resume may escape the regression suite. Aim for at least 80% development Recall@5 on answerable scoped questions and 90% human-supported claims with answer coverage reported alongside. Review every false addition. Freeze thresholds before the held-out run. Publish misses and denominators even if below target.

**Automated tests** — Unit-test duplicate contents headings, hidden facts, truncation, boundary crossing, arithmetic, invalid IDs and route schemas. Use synthetic split/merge examples alongside real excerpts. Mock rate limits, invalid tool calls, missing judges, retries and budget exhaustion. Integration-test persistence, thread isolation, interruption and API status codes. Run offline CI without secrets. Run opt-in provider smoke tests locally. Test a clean Docker build and restart before recording the demo.

### 10. Development plan

Estimate 7–9 weeks at 10–12 focused hours per week, assuming limited UI work. Re-estimate after parsing. Each phase ends with tests, a short demo and a decision note.

| Stage | Deliverable | Exit test |
|---|---|---|
| Week 1 | uv project, manifest, parser and minimal FastAPI | Show the first and last risk in all four filings with working links |
| Week 2 | Gateway, baseline FAISS, scoped citations, first ten development questions | Answer from either issuer and reject a missing year |
| Week 3 | Complete question labels, tree navigator, LangGraph route and thread state | Save a fair retrieval comparison and demonstrate a follow-up |
| Weeks 4–5 | Risk alignment, labels, coverage, review UI and comparison API | Demonstrate prior mention, substantive edit and unresolved case with evidence |
| Week 6 | Judge, repair, middleware, provider failure tests and LangSmith experiments | Show a caught unsupported claim and a fallback trace |
| Week 7 | Live web tool, Deep Agents, approval and bounded report | Rejection makes zero research calls. Approval yields a source-separated brief. |
| Weeks 8–9 | Docker, CI, held-out run, README, video and optional MCP | Reproduce from a clean clone and publish results including failures |

**MVP** ends after week 5 with basic deterministic guardrails, API, two retrieval methods, short-term state and an inspectable risk comparison. **Portfolio release** includes all mandatory capabilities through the final evaluation. **Extensions** include preferences, MCP, more issuers, hybrid search, reranking and limited performance tables. Add one at a time when an observed gap warrants it.

**Deployment** — Build indexes in a one-off container. Mount the resulting corpus read-only into the API and a separate writable SQLite volume for state. Run Streamlit as a second service calling FastAPI. Provide environment variables at runtime. Warm the local embedding model once. For a public demo add authentication, per-user quotas, request limits and a server-side daily budget. Disable arbitrary uploads and anonymous expensive runs. Offer precomputed examples if free tiers are unavailable. No separate vector database, Kubernetes or GPU service is needed.

**Execution walkthrough** — A reviewer selects Microsoft FY2025 and FY2026. The API validates the pair. LangGraph loads the two Item 1A inventories, aligns candidate groups and looks up cached decisions. A changed clause triggers a side-by-side review. The verifier checks that quotes belong to the right periods. The judge flags an unsupported novelty claim. The graph corrects it or withholds it. The UI displays both excerpts and remaining uncertainty. A follow-up about Alphabet resolves its available dates before comparison. A request for outside context starts a separate approved plan.

### 11. Portfolio and interview preparation

Lead the README with a screenshot of a rejected false novelty claim, a one-sentence business problem and a 90-second demo. Include architecture, exact tested installation commands, key setup, data attribution, index rebuild, sample requests, evaluation rubric, benchmark split, results table, example trace, cost limits and failure cases. Include a short section explaining which decisions you made yourself and how you verified generated code. Record a two-minute walkthrough of a success, a failure and a measured tradeoff.

**Resume template, use only after implementation**

- Built a LangGraph and FastAPI application that compares SEC 10-K risk disclosures across fiscal years and presents paired source excerpts for analyst review.
- Benchmarked FAISS and hierarchical vectorless retrieval on [N] held-out questions, measuring [A] versus [B] Recall@5 under an equal context budget.
- Implemented approval-based Deep Agents research, Groq/Gemini fallback and claim verification. Measured [X/Y] supported claims and [Z] p95 latency on [route] using LangSmith traces and manual review.

List only tools you can demonstrate. A concise skills line can group Python, FastAPI, LangChain, LangGraph, Deep Agents, FAISS, Sentence Transformers, LiteLLM, LangSmith, pytest and Docker. Mention vectorless RAG, tool calling, middleware, human approval and LLM evaluation through project outcomes. Add MCP or RAGAS only after use.

**Interview questions to rehearse**

1. Why does a top-five search fail for a complete year-over-year report?
2. How did you detect a table of contents mistaken for Item 1A?
3. Why use normalized inner product, and when would L2 give the same ranking?
4. How can you prove the tree route never uses embeddings?
5. How do you compare two retrievers that return different-sized passages?
6. What evidence distinguishes a removed disclosure from a failed match?
7. How did you handle a single risk splitting into three paragraphs?
8. Why use LangGraph for control and Deep Agents only for research?
9. What happens if an approval request is replayed after a restart?
10. How do you prevent a retrieved page from changing tool permissions?
11. What happens if Gemini becomes both the generator and the judge?
12. Which errors did your judge miss, and did revision reduce completeness?
13. How did you avoid benchmark leakage and what does a two-issuer sample fail to establish?
14. Which capability would you remove first if your daily model quota were halved?

**First coding milestone** — From the pinned Microsoft pair, output a local HTML or Markdown table of risk headings with source excerpts and paragraph IDs. Confirm the autonomous-agent passages manually. Write one regression test before connecting a chat model. This is the fastest way to discover whether the central feature is feasible.

