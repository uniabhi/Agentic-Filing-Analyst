# Agentic Filing Analyst

An evidence-backed Agentic AI system for analyzing SEC 10-K annual
filings, identifying changes in corporate risk disclosures, and
generating structured research reports with verifiable citations.

> Project Status: Under Development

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

## Problem Statement

Corporate annual reports contain extensive risk disclosures that
require significant manual effort to analyze and compare across
multiple fiscal years.

This project aims to automate disclosure analysis using agentic
workflows, retrieval-augmented generation, structured tool calling,
and automated claim verification.

## Planned Features

- Context-grounded question answering with source citations
- Year-over-year risk disclosure comparison
- Cross-company risk analysis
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

## Planned Technology Stack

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
| Evaluation | LLM-as-a-Judge, RAGAS (optional) |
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
- [ ] LangGraph agentic workflows
- [ ] Year-over-year risk comparison engine
- [ ] Guardrails and claim verification
- [ ] LLM evaluation and benchmarking
- [ ] LangSmith observability
- [ ] Deep Agents and web research
- [ ] Human-in-the-loop approval
- [ ] FastAPI integration
- [ ] Streamlit dashboard
- [ ] Automated testing
- [ ] Docker deployment
- [ ] Performance benchmarking

## Evaluation Metrics

- Retrieval Recall@5
- Mean Reciprocal Rank (MRR)
- Context Precision
- Faithfulness
- Answer Relevance
- Citation Accuracy
- Risk Classification F1 Score
- Agent Routing Accuracy
- Response Latency
- Token Consumption

Evaluation results will be published after benchmarking.

## Disclaimer

This project is intended for educational and research purposes.
It does not provide investment advice or financial recommendations.

## License

MIT License
