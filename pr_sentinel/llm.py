"""The one place an LLM is called. Everything else asks this module.

Three things live here that a naive version skips, all of which exist because the
target runtime is a rotating free tier:

* provider indirection  - base_url + model + key come from config, never a literal
* model fallback        - 429/404 on the primary retries once on the fallback ID
* cassette mode         - responses are hashed and recorded to fixtures/, so
                          `--offline` replays a real review with zero network. A
                          demo cannot break because a free model got delisted.

Structured output is done with strict-JSON prompting plus a repair pass, NOT with
`.with_structured_output()`. Free-tier models are unreliable at OpenAI tool-call
schemas; asking for a fenced JSON object and repairing it is far more robust.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from pr_sentinel.config import Settings, get_settings
from pr_sentinel.trace import NodeTrace, timed

T = TypeVar("T", bound=BaseModel)

_RETRYABLE = ("429", "rate limit", "rate-limit", "404", "no endpoints", "temporarily")


class LLMUnavailable(RuntimeError):
    """Raised when neither primary nor fallback model can be reached."""


# --------------------------------------------------------------------- cassettes
def _cassette_key(model: str, system: str, user: str) -> str:
    blob = json.dumps({"m": model, "s": system, "u": user}, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


_UNSAFE = re.compile(r'[<>:"/\\|?*]')


def _safe(node: str) -> str:
    """Node names contain ':' (e.g. "security:repair"). Windows forbids it in paths."""
    return _UNSAFE.sub("__", node).strip(". ")


def _cassette_path(cfg: Settings, node: str, key: str) -> Path:
    return cfg.fixtures_path / _safe(node) / f"{key}.json"


def _read_cassette(cfg: Settings, node: str, key: str) -> str | None:
    p = _cassette_path(cfg, node, key)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))["completion"]
    return None


def _write_cassette(cfg: Settings, node: str, key: str, model: str, prompt: dict, completion: str) -> None:
    p = _cassette_path(cfg, node, key)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps({"model": model, "prompt": prompt, "completion": completion}, indent=2),
        encoding="utf-8",
    )


# ------------------------------------------------------------------- chat client
_clients: dict[tuple, Any] = {}


def get_chat_model(role: str, model_override: str | None = None, cfg: Settings | None = None):
    """Return a LangChain chat model for `role`.

    Any OpenAI-compatible endpoint works: OpenRouter, Groq, Mistral, Together,
    a local vLLM or Ollama server. Only .env decides which.
    """
    cfg = cfg or get_settings()
    model = model_override or cfg.model_for(role)
    ck = (model, cfg.base_url, cfg.temperature, cfg.max_tokens, cfg.reasoning_effort)
    if ck in _clients:
        return _clients[ck]

    from langchain_openai import ChatOpenAI  # imported lazily: eval runs without it

    extra: dict = {}
    if cfg.reasoning_effort:
        # OpenRouter's unified reasoning control. On a reasoning model this is the
        # difference between 1500 thinking tokens and 150 - which on a free tier is
        # the difference between a review finishing and hitting the output cap.
        effort = cfg.reasoning_effort.strip().lower()
        extra["reasoning"] = ({"enabled": False} if effort in ("none", "off", "0")
                              else {"effort": effort})

    client = ChatOpenAI(
        model=model,
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
        timeout=cfg.timeout,
        max_retries=1,
        extra_body=extra or None,
    )
    _clients[ck] = client
    return client


def _invoke_raw(role: str, model: str, system: str, user: str, cfg: Settings) -> tuple[str, dict, str]:
    from langchain_core.messages import HumanMessage, SystemMessage

    client = get_chat_model(role, model_override=model, cfg=cfg)
    resp = client.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    usage = getattr(resp, "usage_metadata", None) or {}
    meta = getattr(resp, "response_metadata", None) or {}
    finish = str(meta.get("finish_reason") or "")
    return (resp.content or ""), usage, finish


def complete(
    node: str,
    role: str,
    system: str,
    user: str,
    cfg: Settings | None = None,
) -> tuple[str, NodeTrace]:
    """Single text completion, with cassette replay, recording and model fallback."""
    cfg = cfg or get_settings()
    model = cfg.model_for(role)
    key = _cassette_key(model, system, user)

    with timed(node, model) as tr:
        if cfg.offline:
            cached = _read_cassette(cfg, node, key)
            if cached is None:
                tr.error = "offline: no fixture recorded for this prompt"
                raise LLMUnavailable(
                    f"[offline] no fixture for {node}/{key}. Re-run once with "
                    f"PRS_RECORD=1 and no --offline to record it."
                )
            tr.cached = True
            return cached, tr

        problems = cfg.validate_for_live_calls()
        if problems:
            raise LLMUnavailable("; ".join(problems))

        try:
            text, usage, finish = _invoke_raw(role, model, system, user, cfg)
        except Exception as exc:  # noqa: BLE001 - we deliberately re-dispatch
            msg = str(exc).lower()
            if cfg.model_fallback and any(sig in msg for sig in _RETRYABLE):
                tr.model = cfg.model_fallback
                text, usage, finish = _invoke_raw(role, cfg.model_fallback, system, user, cfg)
            else:
                raise

        tr.prompt_tokens = int(usage.get("input_tokens", 0) or 0)
        tr.completion_tokens = int(usage.get("output_tokens", 0) or 0)
        # A reasoning model can spend its whole budget thinking and get cut off
        # mid-JSON. That is a token-budget problem, not a "the model is bad at JSON"
        # problem, and the two need very different fixes - so name it precisely.
        if finish == "length":
            tr.error = (f"hit the {cfg.max_tokens}-token output cap (finish_reason=length); "
                        f"raise PRS_LLM_MAX_TOKENS or set PRS_REASONING_EFFORT=low")
            tr.truncated = True

        if cfg.record:
            _write_cassette(cfg, node, key, model, {"system": system, "user": user}, text)
        return text, tr


# ------------------------------------------------------------------ JSON parsing
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str) -> Any:
    """Pull the first JSON object/array out of a model response.

    Free-tier models routinely wrap JSON in prose, fences, or both. This handles
    fences, leading prose, and trailing commas before giving up.
    """
    if not text:
        raise ValueError("empty completion")

    candidates: list[str] = []
    m = _FENCE.search(text)
    if m:
        candidates.append(m.group(1).strip())
    for opener, closer in (("{", "}"), ("[", "]")):
        i, j = text.find(opener), text.rfind(closer)
        if i != -1 and j > i:
            candidates.append(text[i : j + 1])
    candidates.append(text.strip())

    last: Exception | None = None
    for cand in candidates:
        for attempt in (cand, re.sub(r",\s*([}\]])", r"\1", cand)):
            try:
                return json.loads(attempt)
            except json.JSONDecodeError as exc:
                last = exc
    raise ValueError(f"no parseable JSON in completion: {last}")


def complete_model(
    node: str,
    role: str,
    system: str,
    user: str,
    schema: type[T],
    cfg: Settings | None = None,
    repair: bool = True,
) -> tuple[T | None, NodeTrace]:
    """Completion validated into a pydantic model, with one repair round-trip.

    Returns (None, trace) rather than raising on unrecoverable parse failure — a
    single flaky specialist must not take down the whole review.
    """
    cfg = cfg or get_settings()
    text, tr = complete(node, role, system, user, cfg)

    try:
        return schema.model_validate(extract_json(text)), tr
    except (ValueError, ValidationError) as exc:
        # `exc` is unbound once the except block exits - capture it now.
        err = str(exc)[:500]
        if getattr(tr, "truncated", False):
            tr.error = (f"output truncated at {cfg.max_tokens} tokens before the JSON closed. "
                        f"Raise PRS_LLM_MAX_TOKENS (try 4000) or set PRS_REASONING_EFFORT=low.")
            return None, tr
        if not repair or cfg.offline:
            tr.error = f"json parse failed: {err}"
            return None, tr

    repair_user = (
        "Your previous reply was not valid JSON matching the required schema.\n"
        f"Error: {err}\n\nPrevious reply:\n{text[:2000]}\n\n"
        "Reply again with ONLY the corrected JSON object. No prose, no code fences."
    )
    try:
        text2, tr2 = complete(f"{node}:repair", role, system, repair_user, cfg)
        tr.prompt_tokens += tr2.prompt_tokens
        tr.completion_tokens += tr2.completion_tokens
        tr.latency_s = round(tr.latency_s + tr2.latency_s, 3)
        return schema.model_validate(extract_json(text2)), tr
    except Exception as exc2:  # noqa: BLE001
        tr.error = f"json repair failed: {exc2}"
        return None, tr
