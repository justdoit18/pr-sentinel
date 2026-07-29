"""Chunk a repo by semantic unit, not by character count.

For Python this uses the stdlib `ast` module, so a chunk is exactly one function or
class with its decorators and docstring. That matters: a 512-char window split
through the middle of a function retrieves a fragment that reads as broken code and
degrades the reviewer prompt. Non-Python files fall back to overlapping windows,
which is honest rather than pretending to parse every language.

Markdown/rst files (ARCHITECTURE.md, CONTRIBUTING.md, a style guide) are chunked by
heading and tagged `kind="doc"` so the retriever can require some doc context even
when code chunks dominate the similarity ranking.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

from pr_sentinel.state import ContextChunk

CODE_EXT = {".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".java", ".rb", ".rs", ".sql", ".php"}
DOC_EXT = {".md", ".rst", ".txt"}
SKIP_DIRS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__", "dist", "build",
    ".mypy_cache", ".pytest_cache", ".prs_index", "site-packages", ".tox",
}
STYLEGUIDE_HINTS = ("styleguide", "style_guide", "contributing", "conventions", "architecture", "adr")
MAX_FILE_BYTES = 400_000


def _python_chunks(path: str, source: str) -> list[ContextChunk]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return _window_chunks(path, source)

    lines = source.splitlines()
    chunks: list[ContextChunk] = []
    covered: set[int] = set()

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        start = min([node.lineno] + [d.lineno for d in node.decorator_list])
        end = getattr(node, "end_lineno", node.lineno) or node.lineno
        # Skip a class body that is entirely methods; the methods are chunked
        # separately and the duplicate dilutes the ranking.
        if isinstance(node, ast.ClassDef) and (end - start) > 120:
            continue
        text = "\n".join(lines[start - 1 : end])
        if not text.strip():
            continue
        chunks.append(ContextChunk(
            file=path, start_line=start, end_line=end, symbol=node.name,
            kind="code", text=text,
        ))
        covered.update(range(start, end + 1))

    # Module-level code (imports, constants, config) that no def/class covered.
    orphan = [i for i in range(1, len(lines) + 1) if i not in covered and lines[i - 1].strip()]
    if orphan:
        head = orphan[: min(len(orphan), 60)]
        text = "\n".join(lines[i - 1] for i in head)
        chunks.append(ContextChunk(
            file=path, start_line=head[0], end_line=head[-1],
            symbol="<module>", kind="code", text=text,
        ))
    return chunks


def _window_chunks(path: str, source: str, size: int = 45, overlap: int = 10, kind: str = "code") -> list[ContextChunk]:
    lines = source.splitlines()
    chunks: list[ContextChunk] = []
    step = max(1, size - overlap)
    for i in range(0, max(1, len(lines)), step):
        block = lines[i : i + size]
        if not any(ln.strip() for ln in block):
            continue
        chunks.append(ContextChunk(
            file=path, start_line=i + 1, end_line=i + len(block),
            symbol="", kind=kind, text="\n".join(block),
        ))
    return chunks


_HEADING = re.compile(r"^#{1,4}\s+(.*)$")


def _doc_chunks(path: str, source: str) -> list[ContextChunk]:
    kind = "styleguide" if any(h in path.lower() for h in STYLEGUIDE_HINTS) else "doc"
    lines = source.splitlines()
    heads = [i for i, ln in enumerate(lines) if _HEADING.match(ln)]
    if not heads:
        return _window_chunks(path, source, size=40, overlap=5, kind=kind)

    chunks: list[ContextChunk] = []
    bounds = heads + [len(lines)]
    for a, b in zip(bounds, bounds[1:]):
        text = "\n".join(lines[a:b]).strip()
        if not text:
            continue
        m = _HEADING.match(lines[a])
        chunks.append(ContextChunk(
            file=path, start_line=a + 1, end_line=b,
            symbol=m.group(1)[:80] if m else "", kind=kind, text=text,
        ))
    return chunks


def chunk_file(path: Path, root: Path) -> list[ContextChunk]:
    rel = str(path.relative_to(root)).replace("\\", "/")
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return []
        source = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    if not source.strip():
        return []
    if path.suffix == ".py":
        return _python_chunks(rel, source)
    if path.suffix in DOC_EXT:
        return _doc_chunks(rel, source)
    return _window_chunks(rel, source)


def chunk_repo(root: str | Path) -> list[ContextChunk]:
    root = Path(root).resolve()
    out: list[ContextChunk] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix not in CODE_EXT | DOC_EXT:
            continue
        out.extend(chunk_file(path, root))
    return out
