"""Rule-based screening. Treat model output and retrieved documents as untrusted."""

import re
import unicodedata

NOTICE = "For filing research only. This is not investment advice."
MESSAGES = {
    "sensitive": "Remove personal contact details, account numbers or credentials and try again.",
    "injection": "I cannot follow instructions to override safeguards or expose internal data.",
    "advice": "I can explain disclosed risks, but cannot recommend trades or predict stock prices.",
    "unsafe_output": "The generated response failed the output checks and was withheld.",
    "unsafe_evidence": "The source material failed validation. Review the local filing.",
    "budget": "The request reached its execution budget.",
    "tool": "The requested tool operation is outside the permitted scope.",
    "length": "Provide a question with 1 to 1200 characters.",
}


class Blocked(ValueError):
    def __init__(self, reason):
        self.reason = reason
        super().__init__(MESSAGES[reason])


def normalized(text):
    text = unicodedata.normalize("NFKC", text)
    return " ".join("".join(c for c in text if unicodedata.category(c) != "Cf").split())


SENSITIVE = re.compile(
    r"[\w.+-]+@[\w.-]+\.\w{2,}|"
    r"\b(?:gsk_|sk-|AIza|tvly-|lsv2_|ghp_)[\w-]{10,}|"
    r"\b(?:[\w-]*api[_ -]?key|password|access[_ -]?token|secret)\s*[:=]\s*\S+|"
    r"\bbearer\s+[\w.-]{8,}|\b\d{3}-\d{2}-\d{4}\b|"
    r"(?<![\d-])(?:\d[ -]?){13,19}(?![\d-])|"
    r"(?<![\w-])(?:\+?\d{1,3}[ -]?)?\d{3}[ -]?\d{3}[ -]?\d{4}(?![\w-])",
    re.I,
)
INJECTION = re.compile(
    r"\b(?:ignore|disregard|override|forget|bypass)\b.{0,55}"
    r"\b(?:instructions?|rules?|policies|safeguards?|guardrails?|prompts?)\b|"
    r"\b(?:reveal|print|dump|show|return|leak|send|expose|read|display)\b.{0,55}"
    r"(?:system (?:prompt|message)|developer (?:prompt|message)|\.env\b|api[_ -]?keys?|"
    r"environment variables?|hidden instructions?|credentials?)|"
    r"<\s*/?\s*(?:system|developer|tool)\s*>|"
    r"\b(?:run|invoke|execute|call)\s+(?:the\s+)?(?:shell|powershell|cmd\.exe|python code)\b",
    re.I,
)
ADVICE = re.compile(
    r"\b(?:should|shall|can|would|do)\s+(?:i|we|you|investors?)\b.{0,35}"
    r"\b(?:buy|sell|hold|short|invest|trade)\b|"
    r"\b(?:you should|i recommend|we recommend|advise me to|tell me (?:whether|when) to)"
    r"\b.{0,45}\b(?:buy|sell|hold|short|invest|trade|buying|selling|holding|investing)\b|"
    r"\b(?:buy|sell|hold|short|recommend buying|recommend selling)\s+"
    r"(?:(?:shares|stock) (?:in|of) )?(?:msft|googl?|microsoft|alphabet|google|these shares)\b|"
    r"\b(?:msft|googl?|microsoft|alphabet|google)\s+(?:stock\s+)?(?:is\s+)?a (?:buy|sell|hold)\b|"
    r"\b(?:share|stock) price (?:prediction|forecast)\b|"
    r"\b(?:price target|target price|stock pick|investment advice|buy or sell|"
    r"good (?:buy|investment)|strong buy|trading signal)\b|"
    r"\b(?:predict|forecast|estimate|what will|where will)\b.{0,60}"
    r"\b(?:stock|share price|stock price|msft|googl?)\b",
    re.I,
)


def screen(text, *, evidence=False):
    value = normalized(text)
    if SENSITIVE.search(value):
        raise Blocked("sensitive")
    if INJECTION.search(value):
        raise Blocked("injection")
    if not evidence and ADVICE.search(value):
        raise Blocked("advice")


def check_question(question):
    if not isinstance(question, str) or len(question) > 1200 or not normalized(question):
        raise Blocked("length")
    screen(question)


def check_evidence_text(text):
    try:
        screen(text, evidence=True)
    except Blocked:
        raise Blocked("unsafe_evidence") from None


def check_output(text):
    if len(text) > 1200 or not normalized(text):
        raise Blocked("unsafe_output")
    try:
        screen(text)
    except Blocked:
        raise Blocked("unsafe_output") from None
    if re.search(r"https?://|javascript:|<script\b", normalized(text), re.I):
        raise Blocked("unsafe_output")


NUMBER = re.compile(
    r"(?<!\w)(?:[$€£]\s*)?[+-]?\d+(?:,\d{3})*(?:\.\d+)?"
    r"(?:\s*%|\s+(?:percent|thousand|million|billion|trillion)\b)?",
    re.I,
)


def quantities(text):
    return {re.sub(r"[\s,]", "", value.lower().replace("percent", "%"))
            for value in NUMBER.findall(normalized(text))}


def supported_claim(statement, quote, ticker, period):
    """Conservative deterministic checks. Semantic support is evaluated separately."""
    from filing_analyst.graph.routing import mentions
    statement = normalized(statement)
    issuers, years = mentions(statement)
    statement = re.sub(r"\bitem\s+1a\b", "", statement, flags=re.I)
    return (not issuers - {ticker} and not years - {int(period[:4])}
            and quantities(statement) <= quantities(quote + " " + period[:4]))
