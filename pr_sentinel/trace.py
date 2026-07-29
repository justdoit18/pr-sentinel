"""Per-node token + latency accounting.

Cheap to collect, and it turns "I think it's fast" into a table in the README.
"""
from __future__ import annotations

import time
from contextlib import contextmanager

from pydantic import BaseModel, Field


class NodeTrace(BaseModel):
    node: str
    model: str = ""
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached: bool = False           # served from a fixture cassette
    truncated: bool = False        # hit the output token cap mid-response
    error: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class _Timer:
    def __init__(self, trace: NodeTrace) -> None:
        self.trace = trace
        self._t0 = 0.0

    def __enter__(self) -> NodeTrace:
        self._t0 = time.perf_counter()
        return self.trace

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.trace.latency_s = round(time.perf_counter() - self._t0, 3)
        if exc is not None:
            self.trace.error = f"{exc_type.__name__}: {exc}"
        return False


@contextmanager
def timed(node: str, model: str = ""):
    t = NodeTrace(node=node, model=model)
    timer = _Timer(t)
    with timer as tr:
        yield tr
