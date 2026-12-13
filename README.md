# Agentic Filing Analyst

An evidence-backed Agentic AI system for analyzing SEC 10-K annual
filings, identifying changes in corporate risk disclosures, and
generating structured research reports with verifiable citations.

> Project Status: Under Development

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

- [ ] Project setup and configuration
- [ ] SEC filing ingestion and preprocessing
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