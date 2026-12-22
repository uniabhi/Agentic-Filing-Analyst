from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import ValidationError

from filing_analyst.llm.gateway import Gateway, GatewayError
from filing_analyst.llm.settings import GEMINI, GROQ, Settings
from filing_analyst.llm.smoke import RiskMention

MESSAGES = [HumanMessage(content="Private text")]
ANSWER = AIMessage(content="ok", usage_metadata={
    "input_tokens": 10, "output_tokens": 4, "total_tokens": 14,
})


class Failure(Exception):
    def __init__(self, status, wait="0"):
        super().__init__("private provider details")
        self.status_code = status
        self.response = SimpleNamespace(headers={"retry-after": wait})


@pytest.fixture
def gateway(monkeypatch):
    monkeypatch.setattr("filing_analyst.llm.gateway.time.sleep", Mock())
    clients = {model: Mock() for model in [GROQ, GEMINI]}
    for client in clients.values():
        client.invoke.return_value = ANSWER
        client.bind_tools.return_value = client
    settings = Settings(groq_key="fake-one", gemini_key="fake-two", router_model=GEMINI)
    return Gateway(settings, clients=clients)


@pytest.mark.parametrize("role,model", [
    ("generator", GROQ), ("router", GEMINI), ("tool", GROQ), ("judge", GEMINI),
])
def test_route_and_usage(gateway, role, model):
    reply = gateway.invoke(MESSAGES, role=role)
    assert reply.message.content == "ok"
    assert reply.usage.model == model
    assert reply.usage.attempts == 1 and not reply.usage.fallback
    assert (reply.usage.input_tokens, reply.usage.output_tokens) == (10, 4)
    assert reply.usage.latency_ms >= 0


def test_retry_then_fallback(gateway, caplog):
    gateway.clients[GROQ].invoke.side_effect = [TimeoutError(), Failure(503)]
    reply = gateway.invoke(MESSAGES)
    assert reply.usage.attempts == 3
    assert reply.usage.fallback and reply.usage.model == GEMINI
    assert "private provider details" not in caplog.text
    assert "Private text" not in caplog.text


def test_retry_after(gateway):
    import time

    gateway.clients[GROQ].invoke.side_effect = [Failure(429, "2"), ANSWER]
    assert gateway.invoke(MESSAGES).usage.attempts == 2
    time.sleep.assert_called_once_with(2)


def test_long_wait_switches_provider(gateway):
    gateway.clients[GROQ].invoke.side_effect = Failure(429, "60")
    assert gateway.invoke(MESSAGES).usage.attempts == 2
    gateway.clients[GROQ].invoke.assert_called_once()


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_fail_fast(gateway, status):
    gateway.clients[GROQ].invoke.side_effect = Failure(status)
    with pytest.raises(GatewayError) as error:
        gateway.invoke(MESSAGES)
    assert "private provider details" not in str(error.value)
    gateway.clients[GROQ].invoke.assert_called_once()
    gateway.clients[GEMINI].invoke.assert_not_called()


def test_both_unavailable(gateway):
    for client in gateway.clients.values():
        client.invoke.side_effect = Failure(503)
    with pytest.raises(GatewayError, match="3 attempt"):
        gateway.invoke(MESSAGES)


def test_independent_judge(gateway):
    gateway.clients[GEMINI].invoke.side_effect = TimeoutError()
    with pytest.raises(GatewayError):
        gateway.invoke(MESSAGES, role="judge")
    gateway.clients[GROQ].invoke.assert_not_called()


def test_diagnostic_never_falls_back(gateway):
    gateway.clients[GROQ].invoke.side_effect = Failure(429)
    with pytest.raises(GatewayError, match="1 attempt"):
        gateway.invoke(MESSAGES, direct=True)
    gateway.clients[GEMINI].invoke.assert_not_called()


def test_typed_fallback(gateway):
    gateway.clients[GROQ].invoke.side_effect = Failure(429, "30")
    gateway.clients[GEMINI].invoke.return_value = AIMessage(content="", tool_calls=[
        {"name": "RiskMention", "args": {"ticker": "MSFT", "mentions_ai": True}, "id": "a"}
    ])
    value, usage = gateway.structured(MESSAGES, RiskMention)
    assert value.mentions_ai and usage.fallback
    for client in gateway.clients.values():
        client.bind_tools.assert_called_once_with([RiskMention], tool_choice="required")


@pytest.mark.parametrize("calls", [
    [], [{"name": "other", "args": {}, "id": "1"}],
    [{"name": "RiskMention", "args": {"ticker": "MSFT", "mentions_ai": "no"}, "id": "2"}],
])
def test_invalid_output(gateway, calls):
    gateway.clients[GROQ].invoke.return_value = AIMessage(content="", tool_calls=calls)
    with pytest.raises(GatewayError):
        gateway.structured(MESSAGES, RiskMention)


def test_settings(monkeypatch):
    monkeypatch.setattr("filing_analyst.llm.settings.dotenv_values", lambda _: {})
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq")
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-google")
    settings = Settings.from_env()
    assert settings.gemini_key.get_secret_value() == "fake-google"
    assert "fake-" not in repr(settings) + settings.model_dump_json()
    monkeypatch.setenv("GENERATOR_MODEL", "other/model")
    with pytest.raises(ValidationError):
        Settings.from_env()
    monkeypatch.delenv("GROQ_API_KEY")
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        Settings.from_env()


def test_real_router_with_simulated_provider(monkeypatch):
    """Exercise LangChain conversion, LiteLLM deployment selection and retry limits."""
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    import litellm

    calls = []

    def provider(**kwargs):
        calls.append(kwargs["model"])
        if kwargs["model"] == GROQ:
            raise litellm.RateLimitError(message="quota", llm_provider="groq", model=GROQ)
        return litellm.ModelResponse(
            model=GEMINI, choices=[{"message": {"role": "assistant", "content": "ok"},
                                     "finish_reason": "stop", "index": 0}],
            usage={"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12},
        )

    monkeypatch.setattr(litellm, "completion", provider)
    monkeypatch.setattr("filing_analyst.llm.gateway.retry_wait", lambda _: 0)
    gateway = Gateway(Settings(groq_key="fake-one", gemini_key="fake-two"))
    reply = gateway.invoke(MESSAGES)
    assert calls == [GROQ, GROQ, GEMINI]
    assert reply.message.content == "ok"
    assert reply.usage.fallback and reply.usage.output_tokens == 3


def test_custom_models_and_key_alias(monkeypatch):
    monkeypatch.setattr("filing_analyst.llm.settings.dotenv_values", lambda _: {})
    monkeypatch.setenv("GROQ_API_KEY", "fake")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-alias")
    monkeypatch.setenv("TOOL_MODEL", "groq/custom")
    settings = Settings.from_env()
    assert settings.gemini_key.get_secret_value() == "fake-alias"
    assert settings.primary("tool") == "groq/custom"
