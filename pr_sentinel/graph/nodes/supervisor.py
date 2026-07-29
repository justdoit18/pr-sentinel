"""The dynamic routing decision — the piece worth being able to explain cold.

Three-band gate over the deterministic score from diff/signals.py:

    score == 0            -> SKIP  (decided by rule, no LLM call)
    0 < score < FIRE      -> ASK   (LLM adjudicates this one band)
    score >= FIRE (2.0)   -> FIRE  (decided by rule, no LLM call)

Why not let the LLM decide everything: routing accuracy would then be a property of
whichever free model is alive today, the decision would cost a call on every PR
including one-line typo fixes, and the eval would measure sampling noise.

Why not pure rules: regexes cannot tell "user_id from a trusted internal service"
from "user_id from a request body". That judgement is exactly the ambiguous band,
and it is the only band the model is asked about.

The band each reviewer landed in is recorded in RouteDecision.source, so the eval
harness can report rule-decided and LLM-decided accuracy separately.
"""
from __future__ import annotations

from pydantic import BaseModel

from pr_sentinel.config import get_settings
from pr_sentinel.diff.parser import render_for_prompt
from pr_sentinel.llm import LLMUnavailable, complete_model
from pr_sentinel.prompts import SUPERVISOR_SYSTEM, SUPERVISOR_USER
from pr_sentinel.state import ReviewState, RouteDecision, RoutingSignals
from pr_sentinel.trace import NodeTrace, timed

FIRE_THRESHOLD = 2.0        # >= this: the rules are confident enough on their own
ASK_FLOOR = 0.5             # < this: treat as noise, do not spend an LLM call
LLM_DOWN_FALLBACK = 1.0     # if the LLM is unreachable, fire on >= this


class _SupervisorVerdict(BaseModel):
    security: bool | None = None
    performance: bool | None = None
    reason: str = ""


def _band(score: float) -> str:
    if score >= FIRE_THRESHOLD:
        return "fire"
    if score < ASK_FLOOR:
        return "skip"
    return "ask"


def decide_routing(
    signals: RoutingSignals,
    diff_text: str = "",
    use_llm: bool = True,
    pr_ref: str = "",
) -> tuple[RouteDecision, NodeTrace | None]:
    """Pure function: signals in, routing decision out. The eval calls this directly."""
    scores = {"security": signals.score("security"), "performance": signals.score("performance")}
    bands = {k: _band(v) for k, v in scores.items()}

    reviewers = ["style"]                       # always on, lightweight
    source: dict[str, str] = {"style": "always"}
    reasons: list[str] = []
    trace: NodeTrace | None = None

    for kind in ("security", "performance"):
        if bands[kind] == "fire":
            reviewers.append(kind)
            source[kind] = "rule"
            top = sorted(getattr(signals, kind), key=lambda s: -s.weight)[:2]
            reasons.append(f"{kind}: rule-fired ({scores[kind]}) on {', '.join(str(s) for s in top)}")
        elif bands[kind] == "skip":
            source[kind] = "rule"

    undecided = [k for k in ("security", "performance") if bands[k] == "ask"]

    if undecided and use_llm:
        try:
            verdict, trace = complete_model(
                "supervisor", "supervisor", SUPERVISOR_SYSTEM,
                SUPERVISOR_USER.format(
                    loc_added=signals.loc_added, loc_removed=signals.loc_removed,
                    paths="\n".join(f"- {p}" for p in signals.touched_paths[:20]),
                    sec_score=scores["security"],
                    sec_signals="; ".join(f"{s.rule}({s.weight})" for s in signals.security[:6]) or "none",
                    perf_score=scores["performance"],
                    perf_signals="; ".join(f"{s.rule}({s.weight})" for s in signals.performance[:6]) or "none",
                    undecided=", ".join(undecided),
                    diff=diff_text[:6000],
                ),
                _SupervisorVerdict,
            )
        except LLMUnavailable as exc:
            verdict, trace = None, NodeTrace(node="supervisor", error=str(exc)[:200])

        for kind in undecided:
            fired = getattr(verdict, kind, None) if verdict else None
            if fired is None:
                # Model unreachable or ducked the question: fall back to the score.
                fired = scores[kind] >= LLM_DOWN_FALLBACK
                source[kind] = "rule"
                reasons.append(f"{kind}: LLM unavailable, score fallback ({scores[kind]})")
            else:
                source[kind] = "llm"
                reasons.append(
                    f"{kind}: ambiguous ({scores[kind]}), LLM said {'yes' if fired else 'no'}"
                    + (f" - {verdict.reason}" if verdict.reason else "")
                )
            if fired:
                reviewers.append(kind)
    elif undecided:
        for kind in undecided:
            source[kind] = "rule"
            if scores[kind] >= LLM_DOWN_FALLBACK:
                reviewers.append(kind)
                reasons.append(f"{kind}: rules-only mode, score {scores[kind]} >= {LLM_DOWN_FALLBACK}")
            else:
                reasons.append(f"{kind}: rules-only mode, score {scores[kind]} below fallback")

    if not reasons:
        reasons.append("no security or performance signals in this diff; style only")

    order = {"security": 0, "performance": 1, "style": 2}
    return RouteDecision(
        reviewers=sorted(set(reviewers), key=lambda r: order[r]),
        reason="; ".join(reasons),
        source=source,
        scores=scores,
    ), trace


def supervisor_node(state: ReviewState) -> dict:
    cfg = get_settings()
    signals = state.get("signals") or RoutingSignals()
    diff_text = render_for_prompt(state.get("diff_files", []), max_chars=6000)

    with timed("supervisor:gate") as gate:
        # offline still "uses" the LLM - it replays the recorded supervisor call.
        route, llm_trace = decide_routing(
            signals, diff_text, use_llm=True, pr_ref=state.get("pr_ref", "")
        )

    traces = [gate] + ([llm_trace] if llm_trace else [])
    return {"route": route, "traces": traces}
