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
- [ ] LLM gateway implementation
- [ ] FAISS-based RAG
- [ ] Vectorless RAG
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
