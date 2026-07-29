"""The LangGraph state schema — the contract every node reads and writes.

Two design decisions worth defending in an interview:

1. `findings`, `traces` and `errors` use `Annotated[list, operator.add]` reducers.
   The three specialist reviewers are fanned out in PARALLEL via Send(); without a
   reducer LangGraph raises InvalidUpdateError when two branches write the same key.

2. `dropped_findings` is retained rather than discarded. The aggregator throwing away
   a hallucinated line reference is the most interesting thing this system does, so
   the evidence of it needs to survive into the report.
"""
from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field

from pr_sentinel.trace import NodeTrace

Reviewer = Literal["security", "performance", "style"]
Severity = Literal["blocker", "major", "minor", "nit"]


# --------------------------------------------------------------------------- diff
class DiffLine(BaseModel):
    tag: Literal["add", "del", "ctx"]
    new_lineno: int | None = None
    old_lineno: int | None = None
    text: str = ""


class Hunk(BaseModel):
    old_start: int = 0
    new_start: int = 0
    header: str = ""
    lines: list[DiffLine] = Field(default_factory=list)

    @property
    def added(self) -> list[DiffLine]:
        return [ln for ln in self.lines if ln.tag == "add"]

    def new_side_text(self) -> str:
        """Added + context lines, i.e. what the file looks like after the change."""
        return "\n".join(ln.text for ln in self.lines if ln.tag in ("add", "ctx"))


class DiffFile(BaseModel):
    path: str                       # new-side path ("b/..." stripped)
    old_path: str | None = None
    is_new: bool = False
    is_deleted: bool = False
    is_binary: bool = False
    hunks: list[Hunk] = Field(default_factory=list)

    @property
    def language(self) -> str:
        ext = self.path.rsplit(".", 1)[-1].lower() if "." in self.path else ""
        return {
            "py": "python", "js": "javascript", "ts": "typescript", "tsx": "typescript",
            "jsx": "javascript", "go": "go", "java": "java", "rb": "ruby", "rs": "rust",
            "sql": "sql", "yml": "yaml", "yaml": "yaml", "md": "markdown",
            "toml": "toml", "cfg": "config", "ini": "config", "txt": "text",
        }.get(ext, ext or "unknown")

    @property
    def added_lines(self) -> list[DiffLine]:
        return [ln for h in self.hunks for ln in h.added]

    @property
    def loc_added(self) -> int:
        return len(self.added_lines)

    @property
    def loc_removed(self) -> int:
        return sum(1 for h in self.hunks for ln in h.lines if ln.tag == "del")


# ------------------------------------------------------------------------ routing
class Signal(BaseModel):
    """One deterministic piece of evidence for a routing decision.

    Every signal is traceable back to a file and a line, which is what lets the
    routing decision be explained rather than asserted.
    """
    kind: Literal["security", "performance"]
    rule: str                       # e.g. "sql.fstring_execute"
    weight: float
    file: str
    line: int | None = None
    evidence: str = ""

    def __str__(self) -> str:
        loc = f"{self.file}:{self.line}" if self.line else self.file
        return f"{self.rule} @ {loc}"


class RoutingSignals(BaseModel):
    security: list[Signal] = Field(default_factory=list)
    performance: list[Signal] = Field(default_factory=list)
    touched_paths: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    loc_added: int = 0
    loc_removed: int = 0

    def score(self, kind: str) -> float:
        return round(sum(s.weight for s in getattr(self, kind)), 2)


class RouteDecision(BaseModel):
    reviewers: list[str] = Field(default_factory=lambda: ["style"])
    reason: str = ""
    # How each reviewer got decided. This is what makes the eval auditable:
    # you can report accuracy separately for rule-decided vs LLM-decided cases.
    source: dict[str, Literal["rule", "llm", "always"]] = Field(default_factory=dict)
    scores: dict[str, float] = Field(default_factory=dict)


# ----------------------------------------------------------------------- findings
class Finding(BaseModel):
    reviewer: Reviewer
    severity: Severity = "minor"
    file: str
    line: int | None = None         # NEW-side line number
    title: str
    detail: str = ""
    suggestion: str | None = None
    confidence: float = 0.5
    # Set by pr_sentinel.verify.grounding — never by the model.
    grounded: bool = False
    drop_reason: str | None = None

    def key(self) -> tuple:
        return (self.file, self.line, self.title.strip().lower()[:60])


class ContextChunk(BaseModel):
    file: str
    start_line: int = 0
    end_line: int = 0
    symbol: str = ""                # function/class name, "" for window chunks
    kind: str = "code"              # code | doc | styleguide
    text: str = ""
    score: float = 0.0

    def render(self, max_chars: int = 1200) -> str:
        head = f"# {self.file}:{self.start_line}-{self.end_line}"
        if self.symbol:
            head += f"  ({self.symbol})"
        return f"{head}\n{self.text[:max_chars]}"


# -------------------------------------------------------------------------- state
class ReviewState(TypedDict, total=False):
    # --- inputs, immutable after ingest ---
    repo_path: str
    pr_ref: str
    raw_diff: str

    # --- parsed diff ---
    diff_files: list[DiffFile]
    # file -> set of valid NEW-side line numbers. The grounding check is a pure
    # set-membership test against this; no LLM is involved in verification.
    valid_lines: dict[str, set[int]]

    # --- retrieval ---
    retrieval_queries: list[str]
    context_chunks: list[ContextChunk]
    retrieval_rounds: int
    needs_more_context: bool

    # --- routing ---
    signals: RoutingSignals
    route: RouteDecision

    # --- parallel fan-out: reducers are REQUIRED here ---
    findings: Annotated[list[Finding], operator.add]
    traces: Annotated[list[NodeTrace], operator.add]
    errors: Annotated[list[str], operator.add]

    # --- aggregation ---
    merged_findings: list[Finding]
    dropped_findings: list[Finding]
    report_summary: str
    report_md: str
