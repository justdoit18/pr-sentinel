"""Unified-diff parser. No dependencies — a diff is a small, well-specified format.

The important output is not the hunks, it is `valid_lines`: for every file, the set
of NEW-side line numbers that actually appear in the diff. Every line number a model
later cites is checked against that set, which is how hallucinated references get
caught without asking another model whether the first model was lying.
"""
from __future__ import annotations

import re
from pathlib import Path

from pr_sentinel.state import DiffFile, DiffLine, Hunk

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")
_DIFF_RE = re.compile(r"^diff --git a/(.+?) b/(.+)$")


def _strip_prefix(path: str) -> str:
    for p in ("a/", "b/"):
        if path.startswith(p):
            return path[2:]
    return path


def parse_diff(text: str) -> list[DiffFile]:
    files: list[DiffFile] = []
    cur: DiffFile | None = None
    hunk: Hunk | None = None
    new_no = old_no = 0

    for raw in text.splitlines():
        m = _DIFF_RE.match(raw)
        if m:
            cur = DiffFile(path=_strip_prefix(m.group(2)), old_path=_strip_prefix(m.group(1)))
            files.append(cur)
            hunk = None
            continue

        if cur is None:
            # Tolerate a bare `--- / +++ / @@` diff with no `diff --git` header,
            # which is what `git diff > file.diff` piped through some tools produces.
            if raw.startswith("--- "):
                cur = DiffFile(path="unknown", old_path=_strip_prefix(raw[4:].split("\t")[0]))
                files.append(cur)
            else:
                continue

        if raw.startswith("new file mode"):
            cur.is_new = True
            continue
        if raw.startswith("deleted file mode"):
            cur.is_deleted = True
            continue
        if raw.startswith("Binary files") or raw.startswith("GIT binary patch"):
            cur.is_binary = True
            continue
        if raw.startswith("--- "):
            src = _strip_prefix(raw[4:].split("\t")[0])
            cur.old_path = None if src == "/dev/null" else src
            continue
        if raw.startswith("+++ "):
            dst = _strip_prefix(raw[4:].split("\t")[0])
            if dst != "/dev/null":
                cur.path = dst
            continue

        hm = _HUNK_RE.match(raw)
        if hm:
            old_no, new_no = int(hm.group(1)), int(hm.group(3))
            hunk = Hunk(old_start=old_no, new_start=new_no, header=hm.group(5).strip())
            cur.hunks.append(hunk)
            continue

        if hunk is None:
            continue

        if raw.startswith("+"):
            hunk.lines.append(DiffLine(tag="add", new_lineno=new_no, text=raw[1:]))
            new_no += 1
        elif raw.startswith("-"):
            hunk.lines.append(DiffLine(tag="del", old_lineno=old_no, text=raw[1:]))
            old_no += 1
        elif raw.startswith(" ") or raw == "":
            hunk.lines.append(
                DiffLine(tag="ctx", new_lineno=new_no, old_lineno=old_no, text=raw[1:] if raw else "")
            )
            new_no += 1
            old_no += 1
        # "\ No newline at end of file" and anything else: ignored on purpose

    return [f for f in files if f.hunks or f.is_binary or f.is_new or f.is_deleted]


def build_valid_lines(files: list[DiffFile]) -> dict[str, set[int]]:
    """file -> NEW-side line numbers present in the diff (added + context).

    Context lines count as valid: a reviewer may legitimately point at an unchanged
    line inside a hunk ("this new call happens inside the existing loop above").
    """
    out: dict[str, set[int]] = {}
    for f in files:
        if f.is_deleted:
            continue
        lines = {ln.new_lineno for h in f.hunks for ln in h.lines if ln.new_lineno is not None}
        out[f.path] = lines
    return out


def load_diff(source: str | Path) -> str:
    p = Path(source)
    if p.exists():
        return p.read_text(encoding="utf-8", errors="replace")
    raise FileNotFoundError(f"diff file not found: {source}")


def render_for_prompt(files: list[DiffFile], max_chars: int = 12000) -> str:
    """Diff rendered with explicit NEW-side line numbers on every line.

    Models cite line numbers far more accurately when the numbers are printed in
    front of them than when they have to count hunk offsets themselves.
    """
    out: list[str] = []
    for f in files:
        flag = " (new file)" if f.is_new else " (deleted)" if f.is_deleted else ""
        out.append(f"\n=== FILE: {f.path}{flag} [{f.language}] ===")
        if f.is_binary:
            out.append("<binary file, not shown>")
            continue
        for h in f.hunks:
            out.append(f"--- hunk @ new line {h.new_start} {h.header}".rstrip())
            for ln in h.lines:
                if ln.tag == "del":
                    out.append(f"      - | {ln.text}")
                else:
                    mark = "+" if ln.tag == "add" else " "
                    out.append(f"{str(ln.new_lineno or '').rjust(6)} {mark} | {ln.text}")
    text = "\n".join(out)
    if len(text) > max_chars:
        text = text[:max_chars] + f"\n... [diff truncated at {max_chars} chars]"
    return text
