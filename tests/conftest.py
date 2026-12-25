"""Apply offline defaults before pytest imports the application or collects tests."""
import socket

import dotenv
import pytest


def pytest_configure(config):
    patch = pytest.MonkeyPatch()
    config.add_cleanup(patch.undo)
    for name in (
        "GROQ_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "TAVILY_API_KEY",
        "LANGCHAIN_API_KEY", "LANGSMITH_API_KEY", "FILING_API_KEYS", "SEC_USER_AGENT",
        "GENERATOR_MODEL", "ROUTER_MODEL", "TOOL_MODEL", "JUDGE_MODEL",
        "FALLBACK_MODEL", "LLM_TIMEOUT_SECONDS", "FILING_API_URL",
    ):
        patch.delenv(name, raising=False)
    patch.setattr(dotenv, "dotenv_values", lambda *args, **kwargs: {})
    patch.setenv("PYTHON_DOTENV_DISABLED", "1")
    patch.setenv("HF_HUB_OFFLINE", "1")
    patch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    patch.setenv("FILING_TRACE", "off")
    patch.setenv("LANGSMITH_TRACING", "false")
    patch.setenv("LANGCHAIN_TRACING_V2", "false")

    # Windows uses loopback sockets for asyncio. TestClient and MockTransport
    # stay in-process. Stop accidental provider requests before DNS or TCP.
    def require_local(host):
        if host not in (None, "localhost", "127.0.0.1", "::1"):
            raise AssertionError("External networking is disabled in pytest")

    resolve = socket.getaddrinfo

    def local_lookup(host, *args, **kwargs):
        require_local(host)
        return resolve(host, *args, **kwargs)

    def local_only(connect):
        def checked(sock, address):
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                require_local(address[0])
            return connect(sock, address)
        return checked

    patch.setattr(socket, "getaddrinfo", local_lookup)
    for method in ("connect", "connect_ex"):
        patch.setattr(socket.socket, method, local_only(getattr(socket.socket, method)))
