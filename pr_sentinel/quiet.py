"""Silence known-benign third-party startup noise.

Imported first by review.py, before chromadb / huggingface / langgraph load, because
several of these are environment variables that are only read at import time.

Scope is deliberately narrow. This suppresses specific, identified, harmless messages
from dependencies - chromadb's posthog telemetry failing, HuggingFace complaining that
Windows has no symlinks, a langgraph deprecation notice about a default we do not set.
It does NOT touch our own warnings, errors, or the `errors` list in graph state. A tool
that hides its own failures to look clean in a demo is worse than a noisy one.

Set PRS_VERBOSE=1 to disable all of it and see everything.
"""
from __future__ import annotations

import logging
import os
import warnings

_ENV_DEFAULTS = {
    # chromadb: opt out of telemetry entirely. Its posthog client raises
    # "capture() takes 1 positional argument but 3 were given" on some version
    # combinations, which looks alarming and means nothing.
    "ANONYMIZED_TELEMETRY": "False",
    "CHROMA_TELEMETRY_IMPL": "chromadb.telemetry.product.posthog.Posthog",
    # huggingface_hub: Windows without Developer Mode cannot make symlinks. The
    # cache still works, just with duplicated files.
    "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    # kills the "Loading weights: 100%|..." bar and the download bars
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    # transformers: never try to load a TensorFlow/Flax backend. We use torch only,
    # and TF presence is what causes the Keras 3 import failure.
    "USE_TF": "0",
    "USE_FLAX": "0",
    "TRANSFORMERS_VERBOSITY": "error",
    "TOKENIZERS_PARALLELISM": "false",
}

_NOISY_LOGGERS = (
    # "You are sending unauthenticated requests to the HF Hub" is a logger.warning,
    # not a warnings.warn, so a warnings filter cannot touch it.
    "huggingface_hub",
    "huggingface_hub.file_download",
    "huggingface_hub.utils._http",
    "transformers",
    "transformers.modeling_utils",
    "chromadb.telemetry",
    "chromadb.telemetry.product.posthog",
    "chromadb.api.segment",
    "posthog",
    "httpx",
    "urllib3.connectionpool",
    "sentence_transformers.SentenceTransformer",
)


def hush() -> None:
    if os.getenv("PRS_VERBOSE", "").strip().lower() in {"1", "true", "yes"}:
        return

    for key, val in _ENV_DEFAULTS.items():
        os.environ.setdefault(key, val)

    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.CRITICAL)

    # langgraph/langchain pending-deprecation notices about defaults we do not set.
    warnings.filterwarnings("ignore", message=r".*allowed_objects.*")
    warnings.filterwarnings("ignore", category=FutureWarning, module=r"^(langchain|langgraph)")
    warnings.filterwarnings("ignore", message=r".*huggingface_hub cache-system uses symlinks.*")
    warnings.filterwarnings("ignore", message=r".*unauthenticated requests to the HF Hub.*")
    warnings.filterwarnings("ignore", message=r".*resume_download.*")


def quiet_imports():
    """Context manager that swallows warnings raised *during import*.

    Needed because langchain/langgraph emit pending-deprecation notices at module
    import time through their own Warning subclasses, and a module-level
    `filterwarnings` call is not reliably in effect for those - the warning can be
    registered against the importing module before our filter is consulted.
    Suppressing around the import itself always works.

    Only wraps imports. Runtime warnings from our own code still surface.
    """
    import contextlib

    if os.getenv("PRS_VERBOSE", "").strip().lower() in {"1", "true", "yes"}:
        return contextlib.nullcontext()

    @contextlib.contextmanager
    def _cm():
        # Replacing showwarning, not just adding a filter. langchain_core calls
        # warnings.filterwarnings("default", category=LangChainDeprecationWarning)
        # on import, and filterwarnings INSERTS AT THE FRONT of the filter list -
        # so it overrides any ignore filter installed earlier. Filters cannot win
        # that race; swapping the output function can.
        old_show = warnings.showwarning
        warnings.showwarning = lambda *a, **k: None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                yield
        finally:
            warnings.showwarning = old_show

    return _cm()
