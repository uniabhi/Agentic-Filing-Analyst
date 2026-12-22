"""Opt-in live check using a synthetic sentence and no private documents."""

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, ConfigDict

from .gateway import Gateway, GatewayError
from .settings import Settings


class RiskMention(BaseModel):
    """Report the company ticker and whether the passage explicitly mentions AI."""

    model_config = ConfigDict(extra="forbid", strict=True)
    ticker: str
    mentions_ai: bool


def main() -> int:
    try:
        gateway = Gateway(Settings.from_env())
    except Exception as exc:
        print(f"Gateway setup failed ({type(exc).__name__}). Check .env and model IDs.")
        return 1
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Use the RiskMention tool exactly once. Extract only explicit facts."),
        ("human", "{passage}"),
    ])
    messages = prompt.format_messages(passage="Ticker MSFT. Our AI services face competition.")
    failed = False
    for role in ("generator", "judge"):
        try:
            result, usage = gateway.structured(messages, RiskMention, role=role, direct=True)
            if result != RiskMention(ticker="MSFT", mentions_ai=True):
                raise GatewayError("Unexpected extraction")
            print(f"{role} OK {usage}")
        except GatewayError as exc:
            print(f"{role} FAILED {exc}")
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
