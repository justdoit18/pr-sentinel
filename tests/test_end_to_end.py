"""Runs the whole graph with a scripted LLM.

No network, no API key, no embedding model. The scripted model deliberately emits
two bad citations - a line number outside the diff, and a quote of code that is not
there - so this test asserts the thing the project actually claims: hallucinated
references do not reach the report.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import pr_sentinel.llm as llm_mod
from pr_sentinel.graph.build import build_graph, initial_state
from pr_sentinel.trace import NodeTrace

CASE = Path(__file__).resolve().parents[1] / "evals" / "cases" / "24_n_plus_one_in_auth.diff"

SCRIPT = {
    "security": {
        "findings": [
            {"severity": "blocker", "file": "app/api/permissions.py", "line": 24,
             "title": "SQL injection via user_id",
             "detail": "`cur.execute(f\"SELECT 1 FROM acl WHERE project={p.id} AND user={uid}\")` interpolates request input.",
             "suggestion": "Use a parameterised query.", "confidence": 0.95},
            # --- hallucination 1: line 999 is not in the diff
            {"severity": "major", "file": "app/api/permissions.py", "line": 999,
             "title": "Missing CSRF token check", "detail": "No CSRF protection.",
             "suggestion": None, "confidence": 0.6},
            # --- hallucination 2: quotes code that does not exist
            {"severity": "major", "file": "app/api/permissions.py", "line": 21,
             "title": "Unsafe eval", "detail": "The call `eval(request.body)` is dangerous.",
             "suggestion": "Remove it.", "confidence": 0.7},
            # --- hallucination 3: a file that is not in the diff at all
            {"severity": "minor", "file": "app/api/other.py", "line": 3,
             "title": "Hardcoded token", "detail": "A token is committed.",
             "suggestion": None, "confidence": 0.5},
        ]
    },
    "performance": {
        "findings": [
            {"severity": "major", "file": "app/api/permissions.py", "line": 24,
             "title": "N+1 query inside the project loop",
             "detail": "One ACL query runs per project.",
             "suggestion": "Fetch the ACL rows in a single query.", "confidence": 0.9}
        ]
    },
    "style": {"findings": []},
    "aggregator": {
        "findings": [
            {"reviewer": "security", "severity": "blocker", "file": "app/api/permissions.py",
             "line": 24, "title": "SQL injection via user_id",
             "detail": "Request input is interpolated into SQL.",
             "suggestion": "Use a parameterised query.", "confidence": 0.95}
        ],
        "removed": ["N+1 query - same line as the blocker, folded in"],
        "summary": "One blocking SQL injection introduced by this change.",
        "needs_more_context": False,
    },
}


@pytest.fixture
def scripted(monkeypatch):
    calls: list[str] = []

    def fake_complete(node, role, system, user, cfg=None):
        calls.append(node)
        payload = SCRIPT.get(role)
        if payload is None:
            raise AssertionError(f"unscripted role: {role}")
        return json.dumps(payload), NodeTrace(node=node, model="scripted", cached=True)

    monkeypatch.setattr(llm_mod, "complete", fake_complete)
    return calls


def _run():
    graph = build_graph()
    # repo_path="" disables retrieval so the test needs no embedding model.
    return graph.invoke(initial_state(CASE.read_text(), repo_path="", pr_ref="test#1"),
                        {"recursion_limit": 25})


def test_only_the_routed_specialists_are_called(scripted):
    _run()
    assert {"security", "performance", "style"} <= set(scripted)


def test_typo_diff_calls_only_the_style_reviewer(scripted, tmp_path):
    d = Path(__file__).resolve().parents[1] / "evals" / "cases" / "01_docs_typo.diff"
    graph = build_graph()
    graph.invoke(initial_state(d.read_text(), repo_path="", pr_ref="test#2"),
                 {"recursion_limit": 25})
    assert "security" not in scripted and "performance" not in scripted
    assert "style" in scripted


def test_hallucinated_references_never_reach_the_report(scripted):
    final = _run()
    dropped = {f.title for f in final["dropped_findings"]}
    assert "Missing CSRF token check" in dropped      # line not in diff
    assert "Unsafe eval" in dropped                   # quoted code not present
    assert "Hardcoded token" in dropped               # file not in diff
    for f in final["merged_findings"]:
        assert f.grounded
        assert f.line in final["valid_lines"][f.file]


def test_report_renders_routing_and_rejections(scripted):
    md = _run()["report_md"]
    assert "## Routing decision" in md
    assert "Rejected by self-check" in md
    assert "SQL injection" in md
    assert "## Run cost" in md


# --------------------------------------------------------------------------------
# Regression: two reviewers on ONE line must keep their own attribution.
# A string-interpolated query inside a loop is genuinely both an injection and an
# N+1, so this is the common case, not an edge case.
# --------------------------------------------------------------------------------
SCRIPT_SAME_LINE = {
    "security": {"findings": [
        {"severity": "blocker", "file": "app/api/permissions.py", "line": 24,
         "title": "SQL injection via user_id", "detail": "Request input reaches SQL.",
         "suggestion": "Parameterise.", "confidence": 0.95}]},
    "performance": {"findings": [
        {"severity": "major", "file": "app/api/permissions.py", "line": 24,
         "title": "N+1 query inside the project loop", "detail": "One query per project.",
         "suggestion": "Single joined query.", "confidence": 0.9}]},
    "style": {"findings": []},
    "aggregator": {
        "findings": [
            {"reviewer": "security", "severity": "blocker", "file": "app/api/permissions.py",
             "line": 24, "title": "SQL injection via user_id", "detail": "Request input reaches SQL.",
             "suggestion": "Parameterise.", "confidence": 0.95},
            {"reviewer": "performance", "severity": "major", "file": "app/api/permissions.py",
             "line": 24, "title": "N+1 query inside the project loop", "detail": "One query per project.",
             "suggestion": "Single joined query.", "confidence": 0.9},
        ],
        "removed": [], "summary": "Both an injection and an N+1.", "needs_more_context": False,
    },
}


def test_two_reviewers_on_the_same_line_keep_their_own_attribution(monkeypatch):
    def fake_complete(node, role, system, user, cfg=None):
        return json.dumps(SCRIPT_SAME_LINE[role]), NodeTrace(node=node, model="scripted", cached=True)

    monkeypatch.setattr(llm_mod, "complete", fake_complete)
    final = _run()

    merged = final["merged_findings"]
    assert len(merged) == 2, f"both findings should survive, got {len(merged)}"
    by_reviewer = {f.reviewer: f for f in merged}
    assert set(by_reviewer) == {"security", "performance"}
    assert "injection" in by_reviewer["security"].title.lower()
    assert "n+1" in by_reviewer["performance"].title.lower()
    # and neither should have been mis-dropped as a duplicate
    assert not [f for f in final["dropped_findings"] if f.line == 24 and f.drop_reason
                and "duplicate" in f.drop_reason]
