"""Request-local limits shared by tool calls, retries and provider fallbacks."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from time import monotonic

from .policy import Blocked


@dataclass
class Budget:
    providers: int = 8
    tools: int = 2


_current = ContextVar("filing_budget", default=None)
_deadline = ContextVar("tool_deadline", default=None)


def check_deadline():
    deadline = _deadline.get()
    if deadline is not None and monotonic() >= deadline:
        raise Blocked("budget")


@contextmanager
def tool_budget(seconds=120):
    """Reject late results and stop further calls without killing a running thread."""
    consume("tools")
    deadline = monotonic() + seconds
    token = _deadline.set(min(deadline, _deadline.get() or deadline))
    try:
        yield
        check_deadline()
    finally:
        _deadline.reset(token)


@contextmanager
def request_budget(budget=None, *, providers=8):
    # A nested call must never reset an active turn's limits.
    token = _current.set(_current.get() or budget or Budget(providers=providers))
    try:
        yield
    finally:
        _current.reset(token)


def consume(kind):
    check_deadline()
    budget = _current.get()
    if budget is not None:
        left = getattr(budget, kind)
        if left <= 0:
            raise Blocked("budget")
        setattr(budget, kind, left - 1)
