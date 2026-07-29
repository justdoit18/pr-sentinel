#!/usr/bin/env python3
"""Measure whether the supervisor routes to the right specialists.

    python evals/run_routing_eval.py                 # static rules only, no network
    python evals/run_routing_eval.py --hybrid        # rules + LLM on the ambiguous band
    python evals/run_routing_eval.py --json out.json

The default mode makes no LLM call at all, so this runs in CI, costs nothing, and
returns the same numbers every time. `--hybrid` additionally exercises the LLM
tie-breaker and reports rule-decided and LLM-decided accuracy separately - which is
the number that tells you whether the model is helping or just adding variance.

`style` is excluded from the metrics: it fires unconditionally by design, so scoring
it would inflate every number for free.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from pr_sentinel.diff.parser import parse_diff, render_for_prompt  # noqa: E402
from pr_sentinel.diff.signals import compute_signals  # noqa: E402
from pr_sentinel.graph.nodes.supervisor import decide_routing  # noqa: E402

SCORED = ("security", "performance")
HERE = Path(__file__).resolve().parent


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def run(hybrid: bool = False, verbose: bool = True) -> dict:
    spec = yaml.safe_load((HERE / "labels.yaml").read_text())
    cases = spec["cases"]

    conf = {k: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for k in SCORED}
    by_source = {"rule": {"n": 0, "correct": 0}, "llm": {"n": 0, "correct": 0}}
    exact = 0
    rows = []

    for case in cases:
        raw = (HERE / case["file"]).read_text()
        files = parse_diff(raw)
        signals = compute_signals(files)
        diff_text = render_for_prompt(files, max_chars=6000) if hybrid else ""
        route, _ = decide_routing(signals, diff_text, use_llm=hybrid)

        got = set(route.reviewers)
        want = set(case["expected_reviewers"])
        ok = got == want
        exact += ok

        for k in SCORED:
            g, w = k in got, k in want
            conf[k]["tp" if (g and w) else "fp" if g else "fn" if w else "tn"] += 1
            src = route.source.get(k, "rule")
            if src in by_source:
                by_source[src]["n"] += 1
                by_source[src]["correct"] += (g == w)

        rows.append({
            "case": case["case"], "ok": ok,
            "expected": sorted(want), "got": sorted(got),
            "scores": route.scores,
            "decided_by": {k: route.source.get(k, "-") for k in SCORED},
            "reason": route.reason,
        })

    if verbose:
        print(f"\nrouting eval - {'hybrid (rules + LLM tie-break)' if hybrid else 'static rules only'}")
        print("=" * 98)
        print(f"{'case':<28}{'expected':<29}{'got':<29}{'sec/perf score':<16}")
        print("-" * 98)
        for r in rows:
            mark = "PASS" if r["ok"] else "FAIL"
            print(f"{r['case']:<28}{'+'.join(r['expected']):<29}{'+'.join(r['got']):<29}"
                  f"{r['scores'].get('security', 0):>5} /{r['scores'].get('performance', 0):>6}   {mark}")
            if not r["ok"]:
                print(f"{'':<28}-> {r['reason'][:110]}")

        print("-" * 98)
        print(f"exact reviewer-set match: {exact}/{len(cases)} = {exact / len(cases):.1%}\n")
        print(f"{'reviewer':<14}{'precision':>10}{'recall':>10}{'F1':>8}{'TP':>5}{'FP':>5}{'FN':>5}{'TN':>5}")
        for k in SCORED:
            c = conf[k]
            p, r_, f1 = _prf(c["tp"], c["fp"], c["fn"])
            print(f"{k:<14}{p:>10.2f}{r_:>10.2f}{f1:>8.2f}{c['tp']:>5}{c['fp']:>5}{c['fn']:>5}{c['tn']:>5}")

        print("\ndecision provenance (how each security/performance call was made)")
        for src, st in by_source.items():
            if st["n"]:
                print(f"  {src:<6} {st['correct']}/{st['n']} correct = {st['correct'] / st['n']:.1%}")
        if not hybrid:
            print("  (rules-only mode: the LLM tie-breaker was not exercised. Use --hybrid.)")
        print()

    return {
        "mode": "hybrid" if hybrid else "rules",
        "n_cases": len(cases),
        "exact_match": exact / len(cases),
        "per_reviewer": {
            k: dict(zip(("precision", "recall", "f1"), _prf(conf[k]["tp"], conf[k]["fp"], conf[k]["fn"])),
                    **conf[k])
            for k in SCORED
        },
        "by_source": by_source,
        "cases": rows,
    }


def run_repeated(n: int, hybrid: bool = True) -> dict:
    """Run the eval n times and report stability, not just accuracy.

    A single 100% on 26 cases where 8 decisions came from a nondeterministic LLM is
    an anecdote. What matters for a claim like "routing is reliable" is whether the
    same diff routes the same way every time - so this reports the per-run spread and
    names every case that ever flipped.
    """
    runs = []
    per_case: dict[str, list[tuple[str, ...]]] = {}

    for i in range(1, n + 1):
        print(f"--- run {i}/{n} ---", flush=True)
        r = run(hybrid=hybrid, verbose=False)
        runs.append(r)
        for c in r["cases"]:
            per_case.setdefault(c["case"], []).append(tuple(c["got"]))
        print(f"    exact match {r['exact_match']:.1%}", flush=True)

    scores = [r["exact_match"] for r in runs]
    unstable = {case: sorted({"+".join(g) for g in gots})
                for case, gots in per_case.items() if len(set(gots)) > 1}
    n_cases = runs[0]["n_cases"]

    print(f"\n{'=' * 70}")
    print(f"{n} runs, {n_cases} cases, mode={'hybrid' if hybrid else 'rules'}")
    print(f"  exact match  mean {sum(scores) / len(scores):.1%}  "
          f"min {min(scores):.1%}  max {max(scores):.1%}")
    print(f"  stable       {n_cases - len(unstable)}/{n_cases} cases routed identically "
          f"in all {n} runs")
    if unstable:
        print("\n  cases that flipped between runs:")
        for case, variants in unstable.items():
            print(f"    {case:<28} {' | '.join(variants)}")
        print("\n  A flipping case is an ambiguous-band case where the LLM changed its")
        print("  mind. That is the honest cost of the tie-breaker, and the number to")
        print("  quote alongside the accuracy figure.")
    else:
        print(f"\n  no case changed its routing across {n} runs.")

    # aggregate the provenance split across all runs
    agg = {"rule": {"n": 0, "correct": 0}, "llm": {"n": 0, "correct": 0}}
    for r in runs:
        for src, st in r["by_source"].items():
            agg[src]["n"] += st["n"]
            agg[src]["correct"] += st["correct"]
    print("\n  decision provenance across all runs")
    for src, st in agg.items():
        if st["n"]:
            print(f"    {src:<6} {st['correct']}/{st['n']} = {st['correct'] / st['n']:.1%}")
    print()

    return {
        "mode": "hybrid" if hybrid else "rules",
        "runs": n,
        "n_cases": n_cases,
        "exact_match_mean": sum(scores) / len(scores),
        "exact_match_min": min(scores),
        "exact_match_max": max(scores),
        "exact_match_per_run": scores,
        "stable_cases": n_cases - len(unstable),
        "unstable_cases": unstable,
        "by_source_aggregate": agg,
        "last_run": runs[-1],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hybrid", action="store_true", help="let the LLM adjudicate the ambiguous band")
    ap.add_argument("--json", help="write full results here")
    ap.add_argument("--min-exact", type=float, default=0.0, help="fail (exit 1) below this exact-match rate")
    ap.add_argument("--repeat", type=int, default=1,
                    help="run N times and report variance. Only meaningful with --hybrid, "
                         "since rules-only routing is deterministic by construction.")
    args = ap.parse_args()

    if args.repeat > 1:
        res = run_repeated(args.repeat, hybrid=args.hybrid)
    else:
        res = run(hybrid=args.hybrid)

    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2))
        print(f"wrote {args.json}")

    score = res.get("exact_match_mean", res.get("exact_match", 0.0))
    return 1 if score < args.min_exact else 0


if __name__ == "__main__":
    raise SystemExit(main())
