"""Check that a finding points at code that actually exists in the diff.

This is deliberately pure Python with zero LLM involvement. Asking a second model
"is this citation real?" just adds a second thing that can hallucinate; set
membership against the parsed diff cannot.

Three checks, cheapest first:
  1. does the cited file appear in the diff at all (with basename recovery)?
  2. is the cited NEW-side line number inside the diff's line index?
  3. if the finding quotes code, does that text appear on or near the cited line?
"""
from __future__ import annotations

import re

from pr_sentinel.state import DiffFile, Finding

_QUOTE = re.compile(r"`([^`\n]{6,120})`")
_WS = re.compile(r"\s+")


def _norm(s: str) -> str:
    return _WS.sub(" ", s).strip().lower()


def _resolve_file(cited: str, valid_lines: dict[str, set[int]]) -> str | None:
    if cited in valid_lines:
        return cited
    cited_n = cited.lstrip("./").replace("\\", "/")
    if cited_n in valid_lines:
        return cited_n
    # Models often return just the basename, or an a//b-prefixed path.
    base = cited_n.rsplit("/", 1)[-1]
    matches = [p for p in valid_lines if p.rsplit("/", 1)[-1] == base]
    return matches[0] if len(matches) == 1 else None


def _line_text_map(files: list[DiffFile]) -> dict[tuple[str, int], str]:
    out: dict[tuple[str, int], str] = {}
    for f in files:
        for h in f.hunks:
            for ln in h.lines:
                if ln.new_lineno is not None:
                    out[(f.path, ln.new_lineno)] = ln.text
    return out


def verify_findings(
    findings: list[Finding],
    files: list[DiffFile],
    valid_lines: dict[str, set[int]],
    quote_window: int = 4,
) -> tuple[list[Finding], list[Finding]]:
    """Return (grounded, dropped). Dropped findings carry a `drop_reason`."""
    text_map = _line_text_map(files)
    kept: list[Finding] = []
    dropped: list[Finding] = []

    for fnd in findings:
        resolved = _resolve_file(fnd.file, valid_lines)
        if resolved is None:
            fnd.drop_reason = f"cites file '{fnd.file}' which is not in this diff"
            dropped.append(fnd)
            continue
        fnd.file = resolved

        if fnd.line is None:
            # File-level finding: allowed, but flagged as weaker evidence.
            fnd.grounded = True
            fnd.confidence = min(fnd.confidence, 0.6)
            kept.append(fnd)
            continue

        if fnd.line not in valid_lines[resolved]:
            near = sorted(valid_lines[resolved])
            hint = f" (diff covers lines {near[0]}-{near[-1]})" if near else ""
            fnd.drop_reason = f"cites {resolved}:{fnd.line}, which is not in the diff{hint}"
            dropped.append(fnd)
            continue

        quotes = _QUOTE.findall(f"{fnd.title} {fnd.detail}")
        if quotes:
            window = " ".join(
                _norm(text_map.get((resolved, n), ""))
                for n in range(fnd.line - quote_window, fnd.line + quote_window + 1)
            )
            if not any(_norm(q) in window for q in quotes):
                fnd.drop_reason = (
                    f"quotes code not present near {resolved}:{fnd.line}: "
                    f"{quotes[0][:60]!r}"
                )
                dropped.append(fnd)
                continue

        fnd.grounded = True
        kept.append(fnd)

    return kept, dropped
