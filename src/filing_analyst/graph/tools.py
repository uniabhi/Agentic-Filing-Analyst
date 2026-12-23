"""Read-only retrieval tools. Only the workflow supplies their scoped arguments."""

from functools import lru_cache

from langchain_core.tools import tool

from filing_analyst.guardrails.middleware import validate_input
from filing_analyst.ingestion.manifest import resolve
from filing_analyst.rag.context import read_source
from filing_analyst.retrieval.tree import Navigation, retrieve


@lru_cache(maxsize=1)
def encoder():
    from filing_analyst.retrieval.dense import load_model
    return load_model()


def make_tools(gateway):
    @tool
    def dense_search(query: str, ticker: str, year: int) -> dict:
        """Find semantically similar passages in one local filing."""
        validate_input(query)
        resolve(ticker, year)
        from filing_analyst.retrieval.dense import search
        hits = search(query, ticker, year, encoder(), k=5)
        return pack(hits)

    @tool
    def tree_search(query: str, ticker: str, year: int) -> dict:
        """Navigate risk headings and passages in one local filing."""
        validate_input(query)
        trace = Navigation()
        source = read_source(resolve(ticker, year))
        hits = retrieve(query, source, gateway, 5, trace)
        return pack(hits, trace)

    return {"dense": dense_search, "tree": tree_search}


def pack(hits, trace=None):
    """Keep checkpointer data portable. No model or index objects enter state."""
    return {
        "hits": [{"score": score, "text": doc.page_content,
                  "metadata": {key: doc.metadata[key] for key in
                               ("accession", "citation_id", "start", "end")}}
                 for score, doc in hits],
        "navigation": trace.model_dump() if trace else None,
    }
