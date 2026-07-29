"""Parse the diff and build the line index everything downstream depends on."""
from __future__ import annotations

from pr_sentinel.diff.parser import build_valid_lines, parse_diff
from pr_sentinel.diff.signals import compute_signals
from pr_sentinel.state import ReviewState
from pr_sentinel.trace import timed


def ingest_node(state: ReviewState) -> dict:
    with timed("ingest") as tr:
        files = parse_diff(state.get("raw_diff", ""))
        valid = build_valid_lines(files)
        signals = compute_signals(files)

    errors = [] if files else ["ingest: no file changes found in the diff"]
    return {
        "diff_files": files,
        "valid_lines": valid,
        "signals": signals,
        "retrieval_rounds": 0,
        "needs_more_context": False,
        "traces": [tr],
        "errors": errors,
    }
