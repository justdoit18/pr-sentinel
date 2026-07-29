#!/usr/bin/env python3
"""List every zero-cost model on OpenRouter, ranked for THIS project's needs.

Why a script instead of a list in the README: OpenRouter's free lineup rotates on
the order of days. Any list written down is wrong within a fortnight. Run this.

    python scripts/list_free_models.py              # all free models
    python scripts/list_free_models.py --json       # machine readable
    python scripts/list_free_models.py --env        # ready-to-paste .env lines

Two things this checks that eyeballing the website does not:

* it filters on `pricing.prompt == 0`, NOT on the ":free" suffix. Some genuinely
  free models (promo/alpha slots) have no suffix, so a suffix filter misses them.
* it flags `structured_outputs` and `tools` support. Every reviewer node in
  PR-Sentinel wants a JSON object back, so a model without structured output
  support will work but will burn an extra repair call per node.

No API key required - /api/v1/models is a public endpoint.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request

BASE = "https://openrouter.ai/api/v1"
URL = f"{BASE}/models"
UA = {"User-Agent": "pr-sentinel/list-free-models"}


def _get(url: str, timeout: int = 30) -> dict:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:   # noqa: S310 - fixed host
        return json.loads(resp.read().decode("utf-8"))


def fetch() -> list[dict]:
    return _get(URL)["data"]


def has_live_endpoint(model: dict) -> bool | None:
    """Is anyone actually SERVING this model right now?

    /models lists everything OpenRouter knows about, including alpha and promo slots
    with no provider attached. Those return 404 "No endpoints found" the moment you
    call them - which looks exactly like a stale model ID and wastes an afternoon.
    The per-model endpoints route is the only way to tell the difference.

    Returns None if the check itself failed (network, rate limit) so an unknown is
    never silently reported as a working model.
    """
    path = (model.get("links") or {}).get("details")
    url = f"https://openrouter.ai{path}" if path else f"{BASE}/models/{model['id']}/endpoints"
    try:
        data = _get(url, timeout=15).get("data") or {}
        return bool(data.get("endpoints"))
    except Exception:  # noqa: BLE001
        return None


def is_free(m: dict) -> bool:
    p = m.get("pricing") or {}
    try:
        return float(p.get("prompt", 1)) == 0.0 and float(p.get("completion", 1)) == 0.0
    except (TypeError, ValueError):
        return False


def summarise(m: dict) -> dict:
    sup = set(m.get("supported_parameters") or [])
    ctx = (m.get("top_provider") or {}).get("context_length") or m.get("context_length") or 0
    return {
        "id": m["id"],
        "_raw": m,
        "name": m.get("name", ""),
        "context": int(ctx),
        "max_out": (m.get("top_provider") or {}).get("max_completion_tokens") or 0,
        "structured_outputs": "structured_outputs" in sup,
        "tools": "tools" in sup,
        "reasoning": "reasoning" in sup,
        # crude but useful: does the name/description suggest a coding model?
        "coding": any(k in (m["id"] + m.get("description", "")).lower()
                      for k in ("code", "coding", "software engineering", "swe-bench")),
    }


def rank(r: dict) -> tuple:
    """Best-first for PR-Sentinel.

    Servability comes first: a model with no live endpoint is worthless no matter how
    good its spec sheet looks. Then clean JSON, then tool calling, context, coding.
    """
    live = r.get("live")
    return (live is False, live is None, not r["structured_outputs"],
            not r["tools"], -r["context"], not r["coding"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--env", action="store_true", help="print .env lines for the top two")
    ap.add_argument("--no-verify", action="store_true",
                    help="skip the live-endpoint check (faster, but may suggest an unservable model)")
    ap.add_argument("--verify-top", type=int, default=12,
                    help="how many candidates to endpoint-check (default 12)")
    args = ap.parse_args()

    try:
        models = fetch()
    except Exception as exc:  # noqa: BLE001
        print(f"could not reach OpenRouter: {exc}", file=sys.stderr)
        return 1

    rows = sorted((summarise(m) for m in models if is_free(m)), key=rank)

    if not args.no_verify and rows:
        n = min(args.verify_top, len(rows))
        print(f"checking which of the top {n} are actually being served...",
              file=sys.stderr, flush=True)
        for r in rows[:n]:
            r["live"] = has_live_endpoint(r["_raw"])
        rows = sorted(rows, key=rank)

    for r in rows:
        r.pop("_raw", None)

    if not rows:
        print("no zero-cost models returned. Check https://openrouter.ai/models?max_price=0")
        return 1

    if args.json:
        print(json.dumps(rows, indent=2))
        return 0

    if args.env:
        live_rows = [r for r in rows if r.get("live") is not False] or rows
        rows = live_rows
        print("# paste into .env - regenerate with: python scripts/list_free_models.py --env")
        print(f"PRS_LLM_MODEL={rows[0]['id']}")
        if len(rows) > 1:
            print(f"PRS_LLM_MODEL_FALLBACK={rows[1]['id']}")
        return 0

    print(f"{len(rows)} zero-cost models on OpenRouter right now")
    print("ranked for PR-Sentinel: structured output > tool calling > context > coding focus\n")
    print(f"{'model id':<50}{'context':>10}{'live':>7}{'json':>7}{'tools':>7}{'code':>7}")
    print("-" * 88)
    for r in rows:
        live = r.get("live")
        live_s = "yes" if live else ("NO" if live is False else "?")
        print(f"{r['id']:<50}{r['context']:>10,}{live_s:>7}"
              f"{'yes' if r['structured_outputs'] else '-':>7}"
              f"{'yes' if r['tools'] else '-':>7}"
              f"{'yes' if r['coding'] else '-':>7}")
    print(f"\nsuggested:\n  PRS_LLM_MODEL={rows[0]['id']}")
    if len(rows) > 1:
        print(f"  PRS_LLM_MODEL_FALLBACK={rows[1]['id']}")
    print("\nlive  = a provider is actually serving it. 'NO' means the ID resolves but every")
    print("        call returns 404 'No endpoints found'. '?' means unchecked or check failed.")
    print("json  = supports structured output. A '-' still works (the reviewers repair")
    print("        malformed output) but costs roughly one extra call per node.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
