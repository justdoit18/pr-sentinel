"""Single source of truth for every tunable. Nothing else reads os.environ.

The point of this module: swapping provider/model is an .env edit, never a code
edit. That is what makes "free tier now, self-hosted later" a one-line change.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # dotenv is convenience, not a hard dep
    pass


def _s(key: str, default: str = "") -> str:
    return os.getenv(key, default) or default


def _i(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, "") or default)
    except ValueError:
        return default


def _f(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, "") or default)
    except ValueError:
        return default


def _b(key: str, default: bool = False) -> bool:
    raw = (os.getenv(key, "") or "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


ROLES = ("supervisor", "security", "performance", "style", "aggregator")


@dataclass
class Settings:
    # --- LLM ---
    base_url: str = field(default_factory=lambda: _s("PRS_LLM_BASE_URL", "https://openrouter.ai/api/v1"))
    api_key: str = field(default_factory=lambda: _s("PRS_LLM_API_KEY", "NOT_SET"))
    model: str = field(default_factory=lambda: _s("PRS_LLM_MODEL", "REPLACE_WITH_CURRENT_FREE_MODEL_ID"))
    model_fallback: str = field(default_factory=lambda: _s("PRS_LLM_MODEL_FALLBACK"))
    temperature: float = field(default_factory=lambda: _f("PRS_LLM_TEMPERATURE", 0.1))
    # 4000, not 1600: reasoning models spend most of their budget thinking before
    # they emit the JSON, and a response truncated mid-object is unrecoverable.
    max_tokens: int = field(default_factory=lambda: _i("PRS_LLM_MAX_TOKENS", 4000))
    # OpenRouter-compatible knob. "low" or "none" cuts latency and tokens hard on
    # reasoning models; blank leaves the provider default alone.
    reasoning_effort: str = field(default_factory=lambda: _s("PRS_REASONING_EFFORT"))
    timeout: int = field(default_factory=lambda: _i("PRS_LLM_TIMEOUT", 90))

    # --- retrieval ---
    embedding_model: str = field(
        default_factory=lambda: _s("PRS_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    chroma_dir: str = field(default_factory=lambda: _s("PRS_CHROMA_DIR", ".prs_index"))
    top_k: int = field(default_factory=lambda: _i("PRS_TOP_K", 8))
    max_retrieval_rounds: int = field(default_factory=lambda: _i("PRS_MAX_RETRIEVAL_ROUNDS", 2))

    # --- demo safety net ---
    offline: bool = field(default_factory=lambda: _b("PRS_OFFLINE", False))
    record: bool = field(default_factory=lambda: _b("PRS_RECORD", False))
    fixtures_dir: str = field(default_factory=lambda: _s("PRS_FIXTURES_DIR", "fixtures"))

    # --- optional GitHub layer ---
    github_token: str = field(default_factory=lambda: _s("GITHUB_TOKEN"))
    github_repo: str = field(default_factory=lambda: _s("GITHUB_REPO"))

    def model_for(self, role: str) -> str:
        """Per-role model override, falling back to the global model."""
        return _s(f"PRS_MODEL_{role.upper()}") or self.model

    @property
    def fixtures_path(self) -> Path:
        return Path(self.fixtures_dir)

    def validate_for_live_calls(self) -> list[str]:
        problems = []
        if self.api_key in ("", "NOT_SET") or self.api_key.endswith("REPLACE_ME"):
            problems.append("PRS_LLM_API_KEY is not set (copy .env.example -> .env)")
        if "REPLACE_WITH" in self.model:
            problems.append(
                "PRS_LLM_MODEL is still the placeholder. OpenRouter's free list rotates - "
                "pick a current one from https://openrouter.ai/models?max_price=0"
            )
        return problems


_settings: Settings | None = None


def get_settings(refresh: bool = False) -> Settings:
    global _settings
    if _settings is None or refresh:
        _settings = Settings()
    return _settings
