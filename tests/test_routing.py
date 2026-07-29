from pathlib import Path

from pr_sentinel.diff.parser import parse_diff
from pr_sentinel.diff.signals import compute_signals
from pr_sentinel.graph.nodes.supervisor import decide_routing

CASES = Path(__file__).resolve().parents[1] / "evals" / "cases"


def _route(case: str):
    signals = compute_signals(parse_diff((CASES / f"{case}.diff").read_text()))
    route, _ = decide_routing(signals, use_llm=False)
    return set(route.reviewers), route


def test_style_always_runs():
    for case in ("01_docs_typo", "09_sql_fstring", "18_nested_loop"):
        assert "style" in _route(case)[0]


def test_typo_fix_does_not_trigger_a_security_audit():
    got, _ = _route("01_docs_typo")
    assert got == {"style"}


def test_sql_injection_fires_security_by_rule_without_an_llm():
    got, route = _route("09_sql_fstring")
    assert "security" in got
    assert route.source["security"] == "rule"


def test_nested_loop_fires_performance_only():
    got, _ = _route("18_nested_loop")
    assert got == {"performance", "style"}


def test_auth_plus_n_plus_one_fires_both():
    got, _ = _route("24_n_plus_one_in_auth")
    assert got == {"security", "performance", "style"}


def test_routing_is_deterministic_without_the_llm():
    assert _route("25_login_bruteforce_loop")[0] == _route("25_login_bruteforce_loop")[0]
