"""Merge, critique, and — first — mechanically verify.

Order matters and is the whole point: grounding runs BEFORE the LLM aggregator, in
pure Python. A finding that cites a line not present in the diff never reaches the
critic, so the critic cannot be talked into keeping it. The LLM is then left with the
job it is actually good at (dedup, conflict resolution, severity judgement) rather
than the job it is bad at (verifying its own citations).

Rejected findings are kept in `dropped_findings` and printed in the report. That
section is the demo: it is visible evidence the self-check does something.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from pr_sentinel.config import get_settings
from pr_sentinel.diff.parser import render_for_prompt
from pr_sentinel.llm import LLMUnavailable, complete_model
from pr_sentinel.prompts import AGGREGATOR_SYSTEM, AGGREGATOR_USER
from pr_sentinel.state import Finding, ReviewState
from pr_sentinel.trace import NodeTrace, timed
from pr_sentinel.verify.grounding import verify_findings

_SEV_RANK = {"blocker": 0, "major": 1, "minor": 2, "nit": 3}


class _AggFinding(BaseModel):
    reviewer: str = "style"
    severity: str = "minor"
    file: str = ""
    line: int | None = None
    title: str = ""
    detail: str = ""
    suggestion: str | None = None
    confidence: float = 0.5


class _AggOutput(BaseModel):
    findings: list[_AggFinding] = Field(default_factory=list)
    removed: list[str] = Field(default_factory=list)
    summary: str = ""
    needs_more_context: bool = False


def _dedupe(findings: list[Finding]) -> list[Finding]:
    """Cheap exact-ish dedupe before spending a token on the critic."""
    best: dict[tuple, Finding] = {}
    for f in findings:
        k = f.key()
        cur = best.get(k)
        if cur is None or (_SEV_RANK[f.severity], -f.confidence) < (_SEV_RANK[cur.severity], -cur.confidence):
            best[k] = f
    return sorted(best.values(), key=lambda f: (_SEV_RANK[f.severity], f.file, f.line or 0))


def _render(findings: list[Finding]) -> str:
    if not findings:
        return "(none)"
    return "\n".join(
        f"[{i}] {f.reviewer}/{f.severity} {f.file}:{f.line or '-'} conf={f.confidence:.2f}\n"
        f"    {f.title}\n    {f.detail[:400]}"
        + (f"\n    fix: {f.suggestion[:200]}" if f.suggestion else "")
        for i, f in enumerate(findings, 1)
    )


def aggregate_node(state: ReviewState) -> dict:
    cfg = get_settings()
    raw = state.get("findings", [])
    files = state.get("diff_files", [])
    valid = state.get("valid_lines", {})

    # ---- step 1: mechanical grounding. No LLM. -----------------------------
    with timed("verify:grounding") as vt:
        grounded, dropped = verify_findings(raw, files, valid)
        grounded = _dedupe(grounded)

    traces: list[NodeTrace] = [vt]
    errors: list[str] = []

    if not grounded:
        return {
            "merged_findings": [], "dropped_findings": dropped,
            "needs_more_context": False, "traces": traces,
            "errors": errors, "report_summary": "",
        }

    # ---- step 2: editorial pass by the critic ------------------------------
    route = state.get("route")
    user = AGGREGATOR_USER.format(
        pr_ref=state.get("pr_ref", "(local diff)"),
        reviewers=", ".join(route.reviewers) if route else "style",
        routing_reason=route.reason if route else "",
        findings=_render(grounded),
        dropped="\n".join(f"- {f.title} :: {f.drop_reason}" for f in dropped) or "(none)",
        diff=render_for_prompt(files, max_chars=8000),
    )

    try:
        out, tr = complete_model("aggregator", "aggregator", AGGREGATOR_SYSTEM, user, _AggOutput)
        traces.append(tr)
    except LLMUnavailable as exc:
        # Critic unavailable: ship the mechanically-verified findings rather than
        # nothing. Degraded, but honest and still correct.
        errors.append(f"aggregator: {exc}")
        return {"merged_findings": grounded, "dropped_findings": dropped,
                "needs_more_context": False, "traces": traces, "errors": errors}

    if out is None:
        errors.append(f"aggregator: unparseable output ({tr.error}); using verified findings as-is")
        return {"merged_findings": grounded, "dropped_findings": dropped,
                "needs_more_context": False, "traces": traces, "errors": errors}

    # Several reviewers legitimately land on the SAME line - a query built by string
    # interpolation inside a loop is both an injection and an N+1. Keying this index
    # by (file, line) alone silently collapses them, and every finding at that line
    # inherits one arbitrary reviewer's attribution. Key by location -> LIST, then
    # disambiguate on the reviewer the aggregator declared, and consume the match so
    # two aggregator findings can never fold onto the same source finding.
    by_loc: dict[tuple, list[Finding]] = {}
    for f in grounded:
        by_loc.setdefault((f.file, f.line), []).append(f)

    def _claim(a) -> Finding | None:
        bucket = by_loc.get((a.file, a.line))
        if not bucket:
            return None
        for i, cand in enumerate(bucket):          # exact reviewer match wins
            if cand.reviewer == a.reviewer:
                return bucket.pop(i)
        # otherwise pick the closest by title word overlap, so a reworded finding
        # still lands on the right source instead of the first one in the list
        want = set(a.title.lower().split())
        best = max(range(len(bucket)),
                   key=lambda i: len(want & set(bucket[i].title.lower().split())))
        return bucket.pop(best)

    merged: list[Finding] = []
    for a in out.findings:
        base = _claim(a)
        if base is None:
            # The critic invented a location. Refuse it - the whole point of this
            # node is that citations are already verified; new ones are not.
            ghost = Finding(
                reviewer="style", severity="nit", file=a.file, line=a.line,
                title=a.title or "(untitled)", detail=a.detail,
                drop_reason="introduced by the aggregator, not present in any verified finding",
            )
            dropped.append(ghost)
            continue
        merged.append(base.model_copy(update={
            "severity": a.severity if a.severity in _SEV_RANK else base.severity,
            "title": a.title.strip() or base.title,
            "detail": a.detail.strip() or base.detail,
            "suggestion": a.suggestion or base.suggestion,
            "confidence": base.confidence,
        }))

    # Anything still sitting in by_loc was never claimed by the aggregator.
    for bucket in by_loc.values():
        for f in bucket:
            f.drop_reason = "removed by aggregator (duplicate, conflicting, or out of scope)"
            dropped.append(f)

    merged.sort(key=lambda f: (_SEV_RANK[f.severity], f.file, f.line or 0))

    rounds = state.get("retrieval_rounds", 1)
    need_more = bool(out.needs_more_context) and rounds < cfg.max_retrieval_rounds

    return {
        "merged_findings": merged,
        "dropped_findings": dropped,
        "needs_more_context": need_more,
        "report_summary": out.summary,
        "traces": traces,
        "errors": errors,
    }
