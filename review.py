#!/usr/bin/env python3
"""PR-Sentinel CLI.

    python review.py --diff samples/change.diff --repo .
    python review.py --repo owner/name --pr 123 --post
    python review.py --diff samples/change.diff --offline      # replay fixtures
    python review.py --diff samples/change.diff --explain-routing   # no LLM at all
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from pr_sentinel.quiet import hush, quiet_imports

# Must run before chromadb / huggingface / langgraph are imported: several of the
# settings involved are environment variables read once, at import time.
hush()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="review.py", description="Agentic PR reviewer")
    src = p.add_argument_group("input")
    src.add_argument("--repo", default=".",
                     help="local path to the codebase (for RAG), or owner/name when --pr is a number")
    src.add_argument("--pr", help="PR number (fetched from GitHub) or a path to a .diff file")
    src.add_argument("--diff", help="path to a unified diff file (alias for --pr <file>)")

    out = p.add_argument_group("output")
    out.add_argument("--out", help="write the Markdown report here (default: stdout)")
    out.add_argument("--json", action="store_true", help="also emit findings as JSON")
    out.add_argument("--post", action="store_true", help="post the report as a PR comment")

    run = p.add_argument_group("run mode")
    run.add_argument("--offline", action="store_true", help="replay recorded LLM responses from fixtures/")
    run.add_argument("--record", action="store_true", help="record LLM responses into fixtures/")
    run.add_argument("--explain-routing", action="store_true",
                     help="show the routing decision from static rules only and exit (no LLM, no network)")
    run.add_argument("--no-rag", action="store_true", help="skip retrieval (useful when the repo is not local)")
    run.add_argument("--model", help="override PRS_LLM_MODEL for this run")
    run.add_argument("--check-env", action="store_true",
                     help="validate .env and make one tiny live call to prove the model works")
    return p.parse_args(argv)


def _check_env() -> int:
    """Prove the configuration works before you need it to work in front of someone."""
    from pr_sentinel.config import get_settings

    cfg = get_settings(refresh=True)
    mask = (cfg.api_key[:7] + "..." + cfg.api_key[-4:]) if len(cfg.api_key) > 14 else "(not set)"

    print("configuration")
    print(f"  base_url         {cfg.base_url}")
    print(f"  api_key          {mask}")
    print(f"  model            {cfg.model}")
    print(f"  model_fallback   {cfg.model_fallback or '(none)'}")
    print(f"  embedding_model  {cfg.embedding_model}")
    print(f"  chroma_dir       {cfg.chroma_dir}")
    print(f"  offline / record {cfg.offline} / {cfg.record}")

    problems = cfg.validate_for_live_calls()
    if problems:
        print("\nnot ready:")
        for p_ in problems:
            print(f"  - {p_}")
        print("\ncopy .env.example to .env and fill in PRS_LLM_API_KEY and PRS_LLM_MODEL.")
        return 2

    print("\ndependencies")
    missing, broken = [], []
    for mod, why in (("langgraph", "orchestration"), ("langchain_openai", "LLM client"),
                     ("chromadb", "vector store"), ("sentence_transformers", "embeddings")):
        try:
            __import__(mod)
            print(f"  ok       {mod:<22} ({why})")
        except ImportError as exc:
            missing.append(mod)
            print(f"  MISSING  {mod:<22} ({why}) - {exc}")
        except Exception as exc:  # noqa: BLE001
            # A broken native dependency (torch DLLs on Windows, a bad wheel) raises
            # OSError/RuntimeError, not ImportError. Catching only ImportError would
            # kill this health check at the exact moment it is most useful.
            broken.append((mod, str(exc)))
            print(f"  BROKEN   {mod:<22} ({why}) - {type(exc).__name__}: {str(exc)[:160]}")

    if missing:
        print(f"\n  install with: pip install -r requirements.txt")
    if broken:
        print(f"\n  {', '.join(m for m, _ in broken)} installed but will not import.")
        for mod, msg in broken:
            if "Keras 3" in msg or "tf-keras" in msg:
                print("  -> transformers is trying to load its TensorFlow backend and your Keras")
                print("     is v3, which it does not support. sentence-transformers only needs")
                print("     PyTorch, so the fix is to stop it looking at TensorFlow at all:")
                print("       pip install tf-keras          # smallest fix, always works")
                print("       (or set USE_TF=0 in .env to skip the TF backend entirely)")
            elif "numpy" in msg.lower() or "_ARRAY_API" in msg or "binary incompatibility" in msg:
                print(f"  -> {mod}: a NumPy ABI mismatch. Something in this Python install was")
                print("     compiled against NumPy 1.x and you now have 2.x. This is almost always")
                print("     a sign of installing into a shared/global Python. Use a venv:")
                print("       python -m venv .venv")
                print("       .venv\\Scripts\\Activate.ps1      # Windows PowerShell")
                print("       pip install -r requirements.txt")
            elif "DLL" in msg or "WinError" in msg:
                print(f"  -> {mod}: native library failure. "
                      f"pip install --force-reinstall --no-cache-dir {mod}")
            else:
                print(f"  -> {mod}: pip install --force-reinstall --no-cache-dir {mod}")
    broken_names = [m for m, _ in broken]
    if "sentence_transformers" in missing + broken_names or "chromadb" in missing + broken_names:
        print("  (retrieval only - reviews still run with --no-rag)")
    if "langgraph" in missing + broken_names or "langchain_openai" in missing + broken_names:
        print("  (required - reviews cannot run without these)")

    print("\nlive call")
    from pr_sentinel.llm import complete

    try:
        text, tr = complete(
            "check", "supervisor",
            "You are a health check. Reply with exactly the JSON {\"ok\": true} and nothing else.",
            "Reply now.",
        )
    except Exception as exc:  # noqa: BLE001
        print(f"  FAILED   {type(exc).__name__}: {exc}")
        print("\n  If this is a 404, the model ID is stale - OpenRouter's free list rotates.")
        print("  Pick a current one: https://openrouter.ai/models?max_price=0")
        print("  If this is a 429, you are rate limited; set PRS_LLM_MODEL_FALLBACK.")
        return 1

    if tr.model and tr.model != cfg.model:
        print(f"  WARNING  your PRIMARY model '{cfg.model}' did not answer.")
        print(f"           the FALLBACK '{tr.model}' did, in {tr.latency_s:.2f}s "
              f"({tr.prompt_tokens}+{tr.completion_tokens} tokens).")
        print("           reviews will work, but every call pays a failed request first.")
        print("           to see why, blank PRS_LLM_MODEL_FALLBACK in .env and re-run.")
    else:
        print(f"  ok       {tr.model} responded in {tr.latency_s:.2f}s "
              f"({tr.prompt_tokens}+{tr.completion_tokens} tokens)")
    print(f"  reply    {text.strip()[:80]!r}")

    from pr_sentinel.llm import extract_json

    try:
        extract_json(text)
        print("  ok       returns parseable JSON (good sign for the structured reviewers)")
    except ValueError:
        print("  WARNING  did not return clean JSON. It may still work - the reviewers "
              "repair malformed output - but expect an extra call per node.")

    from pathlib import Path as _P

    n = len(list(_P(cfg.fixtures_dir).rglob("*.json"))) if _P(cfg.fixtures_dir).exists() else 0
    print(f"\nfixtures    {n} recorded ({'--offline is usable' if n else 'run once with --record to enable --offline'})")
    return 0


def _load_diff(args) -> tuple[str, str]:
    """-> (raw_diff, pr_ref)"""
    ref = args.diff or args.pr
    if not ref:
        sys.exit("error: pass --diff <file> or --pr <number|file>")

    if Path(ref).exists():
        return Path(ref).read_text(encoding="utf-8", errors="replace"), f"local:{Path(ref).name}"

    if ref.isdigit():
        if "/" not in args.repo:
            sys.exit("error: --pr <number> needs --repo owner/name")
        from pr_sentinel.integrations.github import fetch_pr_diff

        return fetch_pr_diff(args.repo, int(ref))

    sys.exit(f"error: '{ref}' is neither an existing file nor a PR number")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    # CLI flags win over .env; set before config is first read.
    if args.offline:
        os.environ["PRS_OFFLINE"] = "1"
    if args.record:
        os.environ["PRS_RECORD"] = "1"
    if args.model:
        os.environ["PRS_LLM_MODEL"] = args.model

    from pr_sentinel.config import get_settings

    get_settings(refresh=True)

    if args.check_env:
        return _check_env()

    raw_diff, pr_ref = _load_diff(args)

    # ---- static-only mode: no LLM, no embeddings, no network ---------------
    if args.explain_routing:
        from pr_sentinel.diff.parser import parse_diff
        from pr_sentinel.diff.signals import compute_signals
        from pr_sentinel.graph.nodes.supervisor import decide_routing

        files = parse_diff(raw_diff)
        signals = compute_signals(files)
        route, _ = decide_routing(signals, use_llm=False)
        print(f"files:      {', '.join(f.path for f in files)}")
        print(f"scores:     security={route.scores.get('security')} "
              f"performance={route.scores.get('performance')}")
        print(f"reviewers:  {', '.join(route.reviewers)}")
        print(f"decided by: {route.source}")
        print(f"reason:     {route.reason}")
        for s in signals.security + signals.performance:
            print(f"  - [{s.kind}] {s.rule} (w={s.weight}) {s.file}:{s.line or '-'} {s.evidence}")
        return 0

    # ---- full graph run ----------------------------------------------------
    with quiet_imports():
        from pr_sentinel.graph.build import build_graph, initial_state

    repo_path = "" if (args.no_rag or "/" in args.repo and not Path(args.repo).exists()) else args.repo
    state = initial_state(raw_diff, repo_path=repo_path, pr_ref=pr_ref)

    with quiet_imports():
        graph = build_graph()
        final = graph.invoke(state, {"recursion_limit": 25})
    report = final.get("report_md", "(no report produced)")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(report)

    if args.json:
        import json

        print(json.dumps(
            {"findings": [f.model_dump() for f in final.get("merged_findings", [])],
             "dropped": [f.model_dump() for f in final.get("dropped_findings", [])],
             "route": final["route"].model_dump() if final.get("route") else None},
            indent=2, default=str,
        ))

    if args.post:
        if not (args.pr and args.pr.isdigit() and "/" in args.repo):
            print("--post needs --repo owner/name --pr <number>", file=sys.stderr)
            return 2
        from pr_sentinel.integrations.github import post_review_comment

        print("posted:", post_review_comment(args.repo, int(args.pr), report))

    return 1 if any(f.severity == "blocker" for f in final.get("merged_findings", [])) else 0


if __name__ == "__main__":
    raise SystemExit(main())
