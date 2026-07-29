"""Turn a diff into retrieval queries, then into context chunks.

The queries are built from what actually changed — touched symbols, imported names,
file paths — rather than embedding the raw diff text. Embedding a diff directly
retrieves other diffs-shaped text; embedding the *symbols* retrieves the callers and
definitions a reviewer actually needs.

A chunk that is itself inside the changed region is dropped: the reviewer already
has the diff, so re-supplying it wastes the context budget.
"""
from __future__ import annotations

import re

from pr_sentinel.config import Settings, get_settings
from pr_sentinel.retrieval.index import CodeIndex
from pr_sentinel.state import ContextChunk, DiffFile

_SYMBOL = re.compile(r"\b(?:def|class|function|func|type|interface)\s+(\w+)")
_CALL = re.compile(r"\b([a-zA-Z_]\w{3,})\s*\(")
_IMPORT = re.compile(r"^\s*(?:from\s+([\w.]+)|import\s+([\w.]+)|.*require\(['\"]([^'\"]+))")
_STOP = {
    "print", "return", "self", "super", "len", "str", "int", "list", "dict", "set", "range",
    "format", "append", "get", "post", "type", "bool", "float", "tuple", "open", "sorted",
}


def build_queries(files: list[DiffFile], extra: list[str] | None = None, limit: int = 12) -> list[str]:
    symbols: list[str] = []
    imports: list[str] = []
    paths: list[str] = []

    for f in files:
        if f.is_binary:
            continue
        paths.append(f.path.replace("/", " ").rsplit(".", 1)[0])
        for h in f.hunks:
            if h.header:
                symbols.append(h.header.strip())      # git puts the enclosing def here
        for ln in f.added_lines:
            for m in _SYMBOL.finditer(ln.text):
                symbols.append(m.group(1))
            for m in _CALL.finditer(ln.text):
                name = m.group(1)
                if name.lower() not in _STOP:
                    symbols.append(name)
            im = _IMPORT.match(ln.text)
            if im:
                imports.append(next(g for g in im.groups() if g))

    seen: set[str] = set()
    queries: list[str] = []
    for group in (symbols, imports, paths, extra or []):
        for q in group:
            q = q.strip()
            if len(q) < 3 or q.lower() in seen:
                continue
            seen.add(q.lower())
            queries.append(q)
    # Always ask for convention context - the style reviewer is useless without it.
    queries.append("coding conventions style guide naming")
    queries.append("architecture overview module responsibilities")
    return queries[:limit]


def _overlaps_change(chunk: ContextChunk, valid_lines: dict[str, set[int]]) -> bool:
    lines = valid_lines.get(chunk.file)
    if not lines:
        return False
    return any(chunk.start_line <= n <= chunk.end_line for n in lines)


def retrieve(
    repo_path: str,
    files: list[DiffFile],
    valid_lines: dict[str, set[int]],
    extra_queries: list[str] | None = None,
    cfg: Settings | None = None,
    top_k: int | None = None,
) -> tuple[list[ContextChunk], list[str]]:
    cfg = cfg or get_settings()
    queries = build_queries(files, extra_queries)
    index = CodeIndex(repo_path, cfg)
    index.build()
    hits = index.query(queries, top_k=top_k or cfg.top_k)

    kept = [c for c in hits if not _overlaps_change(c, valid_lines)]
    # Guarantee at least one convention/architecture doc survives the ranking.
    docs = [c for c in hits if c.kind in ("doc", "styleguide")]
    for d in docs[:2]:
        if d not in kept:
            kept.append(d)
    return kept[: (top_k or cfg.top_k) * 2], queries


def render_context(chunks: list[ContextChunk], max_chars: int = 6000) -> str:
    if not chunks:
        return "(no related context retrieved)"
    out, used = [], 0
    for c in chunks:
        block = c.render()
        if used + len(block) > max_chars:
            break
        out.append(block)
        used += len(block)
    return "\n\n".join(out)
