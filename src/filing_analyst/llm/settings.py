"""Model choices and secrets for the in-process LiteLLM router."""

import os
import re
from typing import Literal

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from filing_analyst.config import PROJECT_ROOT

Role = Literal["generator", "router", "tool", "judge"]
GROQ = "groq/openai/gpt-oss-20b"
GEMINI = "gemini/gemini-3.1-flash-lite"


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    groq_key: SecretStr = Field(exclude=True)
    gemini_key: SecretStr = Field(exclude=True)
    generator_model: str = GROQ
    router_model: str = GROQ
    tool_model: str = GROQ
    judge_model: str = GEMINI
    fallback_model: str = GEMINI
    timeout: float = Field(default=25, gt=0, le=120)

    @field_validator("generator_model", "router_model", "tool_model", "judge_model", "fallback_model")
    @classmethod
    def check_model(cls, name: str) -> str:
        if not re.fullmatch(r"(?:gemini|groq)/[A-Za-z0-9][A-Za-z0-9._/-]*", name):
            raise ValueError("Expected a groq/ or gemini/ model ID")
        return name

    @classmethod
    def from_env(cls) -> "Settings":
        env = {**dotenv_values(PROJECT_ROOT / ".env"), **os.environ}
        groq = env.get("GROQ_API_KEY")
        gemini = env.get("GOOGLE_API_KEY") or env.get("GEMINI_API_KEY")
        if not groq or not gemini:
            raise ValueError("Set GROQ_API_KEY and GOOGLE_API_KEY (or GEMINI_API_KEY)")
        models = {k.lower(): env[k] for k in (
            "GENERATOR_MODEL", "ROUTER_MODEL", "TOOL_MODEL", "JUDGE_MODEL", "FALLBACK_MODEL"
        ) if env.get(k)}
        return cls(groq_key=groq, gemini_key=gemini,
                   timeout=env.get("LLM_TIMEOUT_SECONDS") or 25, **models)

    def primary(self, role: Role) -> str:
        return {"generator": self.generator_model, "router": self.router_model,
                "tool": self.tool_model, "judge": self.judge_model}[role]
