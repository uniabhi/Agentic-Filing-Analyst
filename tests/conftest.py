import pytest


@pytest.fixture(autouse=True)
def offline_tracing(monkeypatch):
    """Do not export tests using the developer's credentials."""
    monkeypatch.setenv("FILING_TRACE", "off")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
