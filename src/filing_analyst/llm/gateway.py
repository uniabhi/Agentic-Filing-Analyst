"""One synchronous entry point for LangChain chat and typed tool calls."""

import logging
import os
import random
import time
from dataclasses import dataclass
from typing import TypeVar

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ValidationError

from filing_analyst.guardrails.budget import consume, reserve_input
from filing_analyst.observability import span

from .settings import Role, Settings

LOG = logging.getLogger(__name__)
Schema = TypeVar("Schema", bound=BaseModel)


class GatewayError(RuntimeError):
    """Safe to show to callers. Provider exception bodies may contain secrets."""


@dataclass(frozen=True)
class Usage:
    model: str
    attempts: int
    fallback: bool
    latency_ms: int
    input_tokens: int | None
    output_tokens: int | None


@dataclass(frozen=True)
class Reply:
    message: AIMessage
    usage: Usage


def build_clients(settings: Settings) -> dict:
    # Use packaged metadata during startup, including offline tests.
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    import litellm
    from langchain_litellm import ChatLiteLLMRouter

    litellm.suppress_debug_info = True
    # Provider URLs can include authentication parameters.
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
    for name in ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy"):
        logging.getLogger(name).setLevel(logging.CRITICAL)
    names = sorted({settings.generator_model, settings.judge_model, settings.router_model,
                    settings.tool_model, settings.fallback_model})
    deployments = []
    for index, name in enumerate(names):
        key = settings.groq_key if name.startswith("groq/") else settings.gemini_key
        deployments.append({
            "model_name": f"filing-{index}",
            "litellm_params": {"model": name, "api_key": key.get_secret_value(),
                               "timeout": settings.timeout, "max_retries": 0},
        })
    # The gateway owns retries. Avoid multiplying attempts across three layers.
    router = litellm.Router(model_list=deployments, num_retries=0, max_fallbacks=0,
                            disable_cooldowns=True, timeout=settings.timeout)
    return {
        name: ChatLiteLLMRouter(router=router, model_name=f"filing-{index}",
                                max_retries=0, request_timeout=settings.timeout,
                                max_tokens=1024, temperature=0)
        for index, name in enumerate(names)
    }


def transient(error: Exception) -> bool:
    status = getattr(error, "status_code", None)
    return (status in {408, 429, 500, 502, 503, 504}
            or isinstance(error, (TimeoutError, ConnectionError))
            or type(error).__name__ in {"Timeout", "APIConnectionError", "RateLimitError"})


def retry_wait(error: Exception) -> float | None:
    """Skip a long or unparseable provider wait and try the alternate instead."""
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    try:
        seconds = float(headers.get("retry-after", headers.get("Retry-After", 0)))
    except (TypeError, ValueError):
        return None
    return max(seconds, 0.5 + random.uniform(0, 0.25)) if 0 <= seconds <= 2 else None


class Gateway:
    def __init__(self, settings: Settings, *, clients=None):
        self.settings = settings
        self.clients = clients if clients is not None else build_clients(settings)

    def invoke(self, messages: list[BaseMessage], *, role: Role = "generator",
               tools: list[BaseTool | type[BaseModel]] | None = None,
               direct: bool = False, require_tool: bool = False) -> Reply:
        """Direct diagnostics and judge calls never silently switch providers."""
        primary = self.settings.primary(role)
        fallback = self.settings.fallback_model
        routes = [primary]
        if not direct and role != "judge" and primary != fallback:
            routes.append(fallback)
        start = time.monotonic()
        attempts = 0
        for model in routes:
            client = self.clients[model]
            if tools:
                client = (client.bind_tools(tools, tool_choice="required")
                          if require_tool else client.bind_tools(tools))
            for attempt in range(2 if model == primary and not direct else 1):
                reserve_input(messages, tools)
                consume("providers")
                attempts += 1
                try:
                    with span(role, "llm") as run:
                        run["extra"] = {"metadata": {"ls_model_name": model,
                            "ls_provider": model.split("/")[0], "attempt": attempts,
                            "fallback": model != primary}}
                        try:
                            message = client.invoke(messages)
                        except Exception as error:
                            run["error"] = "transient" if transient(error) else "provider_failure"
                            raise
                        counts = message.usage_metadata or {}
                        if all(type(counts.get(k)) is int for k in ("input_tokens", "output_tokens")):
                            run["outputs"] = {"usage_metadata": {
                                "input_tokens": counts["input_tokens"],
                                "output_tokens": counts["output_tokens"],
                                "total_tokens": counts["input_tokens"] + counts["output_tokens"]}}
                except Exception as exc:
                    kind = type(exc).__name__
                    LOG.warning("model=%s attempt=%d error=%s", model, attempts, kind)
                    if not transient(exc):
                        raise GatewayError(f"{model} failed ({kind})") from None
                    if model == primary and not attempt and not direct:
                        delay = retry_wait(exc)
                        if delay is not None:
                            time.sleep(delay)
                            continue
                    break
                tokens = message.usage_metadata or {}
                usage = Usage(model, attempts, model != primary,
                              round((time.monotonic() - start) * 1000),
                              tokens.get("input_tokens"), tokens.get("output_tokens"))
                LOG.info("role=%s %s", role, usage)
                return Reply(message, usage)
        raise GatewayError(f"Provider unavailable after {attempts} attempt(s) ({kind})")

    def structured(self, messages: list[BaseMessage], schema: type[Schema], *,
                   role: Role = "generator", direct: bool = False) -> tuple[Schema, Usage]:
        reply = self.invoke(messages, role=role, tools=[schema], direct=direct, require_tool=True)
        calls = reply.message.tool_calls
        if (reply.message.invalid_tool_calls or len(calls) != 1
                or calls[0]["name"] != schema.__name__):
            raise GatewayError("Expected exactly one matching structured tool call")
        try:
            result = schema.model_validate(calls[0]["args"])
        except ValidationError:
            raise GatewayError("Tool arguments failed schema validation") from None
        return result, reply.usage
