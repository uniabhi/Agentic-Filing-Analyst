# Agentic Filing Analyst

[![Offline tests](https://github.com/uniabhi/Agentic-Filing-Analyst/actions/workflows/ci.yml/badge.svg)](https://github.com/uniabhi/Agentic-Filing-Analyst/actions/workflows/ci.yml)
[Architecture](docs/architecture.md) · [Setup and API](docs/guide.md) · [Benchmark results](docs/results.md) · [MIT license](LICENSE)

Compare risk disclosures across two SEC 10-K filings, inspect the original passages and decide which changes deserve a closer look. Analysts can ask follow-up questions or approve a separate search for dated company publications.

**Did Microsoft first mention autonomous AI agents in FY2026?** No. Its [FY2025 filing](https://www.sec.gov/Archives/edgar/data/789019/000095017025100235/msft-20250630.htm#item_1a_risk_factors) already discussed human review for autonomous agents. The [FY2026 filing](https://www.sec.gov/Archives/edgar/data/789019/000119312526323660/msft-20260630.htm#item_1a_risk_factors) added “or other forms of human oversight.” [Check both passages locally](docs/architecture.md#verify-the-example) without an LLM.

![Filing Analyst dashboard showing four SEC filings, 105 risk headings, 548 passages and a partial Microsoft comparison](docs/assets/overview.png)

## Choose the right workflow

| Task | What the application does | External calls after setup |
|---|---|---|
| Compare years | Scores every old/new risk pair, shows both headings and flags uncertain matches for review. | None with the default review limit of zero |
| Ask filings | LangGraph routes a scoped question to FAISS or hierarchical vectorless retrieval. LangChain tools return evidence for a structured, cited answer. | Groq or Gemini |
| Research | Pauses for approval before Deep Agents delegates to filing and web specialists. Dated issuer context stays separate from filing evidence. | Models, Tavily and approved issuer pages after approval |
| Evaluation | Displays saved retrieval scores, timings and answer checks. | None |

The [filing manifest](data/filings.csv) pins Microsoft FY2025–26 and Alphabet FY2024–25. The parser extracts **Item 1A, Risk Factors**. The application supports separate peer answers and consecutive-year comparisons within one issuer. It does not provide investment advice.

## Run locally

Use Python 3.11 and UV from the repository root. The portable tests require no credentials, model downloads or SEC files after dependency installation.

```powershell
git clone https://github.com/uniabhi/Agentic-Filing-Analyst.git
Set-Location Agentic-Filing-Analyst
uv sync --locked --group dev
uv run --offline --locked pytest -q -m "not local_corpus"
```

### Demo without model keys

For the first download, copy `.env.example` to `.env` if it does not already exist and set `SEC_USER_AGENT` to your contact email. Keep `.env` private. The first setup needs internet access for four SEC documents and the pinned Hugging Face MiniLM model. Indexing runs on CPU.

```powershell
uv run --locked python -m filing_analyst.ingestion.download
uv run --locked python -m filing_analyst.ingestion.parse
uv run --locked python -m filing_analyst.retrieval.dense build
uv run --locked python -m filing_analyst.api
```

In a second terminal at the repository root, run the dashboard.

```powershell
uv run --locked streamlit run src/filing_analyst/ui/app.py
```

1. Open [Streamlit](http://127.0.0.1:8501). In **Compare years**, choose Microsoft FY2025–26, keep **Maximum new model reviews** at **0** and click **Compare filings**.
2. Inspect the side-by-side headings and expand **Evidence**. Expect a partial report with 4 unchanged, 16 pending and 4 unresolved groups. Pending groups still need review.
3. Open **Research**, create a plan, inspect the limits and choose **Reject plan**. Then open **Evaluation** to see the saved measurements.

For containers, follow the [Docker Compose guide](docs/guide.md#phase-17--docker-compose-deployment). Docker uses ports 18501 and 18000. The native [FastAPI docs](http://127.0.0.1:8000/docs) use port 8000.

### Enable hosted features

Configure `GROQ_API_KEY` and `GOOGLE_API_KEY` for model calls. Approved research also uses `TAVILY_API_KEY`. The LiteLLM gateway handles model selection and transient failures. Traces stay local by default, with [optional LangSmith export](docs/guide.md#phase-11--observability). Hosted calls can consume quota. Keep this single-worker demo on a trusted local machine.

## What the benchmark showed

The [paired pilot](benchmarks/retrieval_pilot.json) used the same 12 factual development questions and evidence labels for both retrievers.

| Method | Recall@5 | Mean reciprocal rank | Context precision |
|---|---:|---:|---:|
| FAISS + MiniLM | 11/12 (91.7%) | 0.917 | 20.0% |
| Vectorless tree navigation | 6/12 (50.0%) | 0.500 | 45.8% |

Tree navigation returned fewer windows and missed more evidence. One provider failure counted as a miss. Both methods missed the Microsoft capacity question. The labeled chunk ranked **31st** in FAISS.

- **Local performance** measured 31 ms median and 47 ms p95 across 60 warm retrievals, including context assembly. Generation and HTTP time are excluded.
- **Comparison coverage** accounted for all 105 parsed risk headings across 1,382 candidate pairs. Matching accuracy needs human labels.
- **Answer quality** remains provisional. In a separate two-question trial, all three quotes matched the filings, yet the independent judge flagged one unsupported claim.

See the [methodology, raw samples and limitations](docs/results.md). The [project plan](docs/BUILD_PLAN.md) describes a larger human-reviewed evaluation that remains open.

## Explore the implementation

- [Architecture and worked example](docs/architecture.md) · [LangGraph workflow](docs/workflow.md) · [Engineering decisions](docs/decisions.md)
- [Setup, commands and API reference](docs/guide.md) · [Application code](src/filing_analyst) · [Tests](tests) · [CI workflow](.github/workflows/ci.yml)
