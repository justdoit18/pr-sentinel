"""RAG step. Runs before routing so the supervisor and every specialist share context.

Re-entrant: the aggregator can send control back here for one more round with
broader queries when it decides it cannot judge a finding on what it was given.
"""
from __future__ import annotations

from pr_sentinel.config import get_settings
from pr_sentinel.retrieval.retriever import retrieve
from pr_sentinel.state import ReviewState
from pr_sentinel.trace import timed


def retrieve_node(state: ReviewState) -> dict:
    cfg = get_settings()
    rnd = state.get("retrieval_rounds", 0)
    files = state.get("diff_files", [])
    errors: list[str] = []
    chunks, queries = [], []

    # Second pass casts a wider net rather than repeating the identical query.
    extra = None
    top_k = cfg.top_k
    if rnd >= 1:
        extra = ["error handling", "validation", "tests", "configuration"]
        top_k = cfg.top_k * 2

    with timed("retrieve") as tr:
        if files and state.get("repo_path"):
            try:
                chunks, queries = retrieve(
                    state["repo_path"], files, state.get("valid_lines", {}),
                    extra_queries=extra, cfg=cfg, top_k=top_k,
                )
            except Exception as exc:  # noqa: BLE001
                # No index (or no embedding model installed) must not kill the review.
                errors.append(f"retrieve: {type(exc).__name__}: {exc}")
                tr.error = str(exc)[:200]

    return {
        "context_chunks": chunks,
        "retrieval_queries": queries,
        "retrieval_rounds": rnd + 1,
        "needs_more_context": False,
        "traces": [tr],
        "errors": errors,
    }
