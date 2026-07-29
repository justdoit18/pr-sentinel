"""The three specialist reviewers.

They are one parameterised function rather than three near-identical modules: the
only thing that differs is the system prompt and which static signals get handed
over. Duplicating the body three times would just be three places to fix a bug.

All three write to `findings`, which is why that key needs an `operator.add` reducer
in the state schema — they run concurrently.
"""
from __future__ import annotations

from pydantic import BaseModel, Field, ValidationError

from pr_sentinel.diff.parser import render_for_prompt
from pr_sentinel.llm import LLMUnavailable, complete_model
from pr_sentinel.prompts import (
    PERFORMANCE_SYSTEM,
    REVIEWER_USER,
    SECURITY_SYSTEM,
    STYLE_SYSTEM,
)
from pr_sentinel.retrieval.retriever import render_context
from pr_sentinel.state import Finding, ReviewState
from pr_sentinel.trace import NodeTrace

SYSTEMS = {
    "security": SECURITY_SYSTEM,
    "performance": PERFORMANCE_SYSTEM,
    "style": STYLE_SYSTEM,
}


class _RawFinding(BaseModel):
    severity: str = "minor"
    file: str = ""
    line: int | None = None
    title: str = ""
    detail: str = ""
    suggestion: str | None = None
    confidence: float = 0.5


class _ReviewerOutput(BaseModel):
    findings: list[_RawFinding] = Field(default_factory=list)


_SEVERITIES = {"blocker", "major", "minor", "nit"}


def _coerce(raw: _RawFinding, reviewer: str) -> Finding | None:
    if not raw.title.strip() or not raw.file.strip():
        return None
    sev = raw.severity.strip().lower()
    if sev not in _SEVERITIES:
        sev = {"critical": "blocker", "high": "major", "medium": "minor",
               "low": "nit", "info": "nit", "warning": "minor"}.get(sev, "minor")
    try:
        conf = min(max(float(raw.confidence), 0.0), 1.0)
    except (TypeError, ValueError):
        conf = 0.5
    return Finding(
        reviewer=reviewer, severity=sev, file=raw.file.strip(), line=raw.line,
        title=raw.title.strip()[:160], detail=raw.detail.strip(),
        suggestion=(raw.suggestion or None), confidence=conf,
    )


def run_reviewer(state: ReviewState, reviewer: str) -> dict:
    signals = state.get("signals")
    relevant = getattr(signals, reviewer, []) if signals and reviewer != "style" else []
    signal_text = "\n".join(f"- {s.rule} @ {s.file}:{s.line or '?'} - {s.evidence}" for s in relevant[:10])

    user = REVIEWER_USER.format(
        pr_ref=state.get("pr_ref", "(local diff)"),
        context=render_context(state.get("context_chunks", [])),
        signals=signal_text or "(none - use your own judgement)",
        diff=render_for_prompt(state.get("diff_files", [])),
    )

    try:
        out, tr = complete_model(reviewer, reviewer, SYSTEMS[reviewer], user, _ReviewerOutput)
    except LLMUnavailable as exc:
        return {"findings": [], "traces": [NodeTrace(node=reviewer, error=str(exc)[:200])],
                "errors": [f"{reviewer}: {exc}"]}
    except (ValidationError, Exception) as exc:  # noqa: BLE001
        return {"findings": [], "traces": [NodeTrace(node=reviewer, error=str(exc)[:200])],
                "errors": [f"{reviewer}: {type(exc).__name__}: {exc}"]}

    if out is None:
        return {"findings": [], "traces": [tr],
                "errors": [f"{reviewer}: unparseable output ({tr.error})"]}

    findings = [f for f in (_coerce(r, reviewer) for r in out.findings) if f]
    return {"findings": findings, "traces": [tr], "errors": []}


def security_node(state: ReviewState) -> dict:
    return run_reviewer(state, "security")


def performance_node(state: ReviewState) -> dict:
    return run_reviewer(state, "performance")


def style_node(state: ReviewState) -> dict:
    return run_reviewer(state, "style")
