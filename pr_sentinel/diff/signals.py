"""Deterministic routing features — the "rules gate" half of the hybrid supervisor.

Why this exists instead of just asking the LLM "does this diff touch security?":

* it is free, instant, and identical on every run, so the routing eval measures the
  system rather than the model's mood on a rate-limited free tier;
* every signal carries a file, a line and the matched text, so the routing decision
  can be *explained* in the report instead of asserted;
* it degrades gracefully — if the LLM is unreachable, routing still works.

The LLM is only consulted for the middle band where the rules are genuinely unsure.
See pr_sentinel/graph/nodes/supervisor.py for the thresholds.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from pr_sentinel.state import DiffFile, RoutingSignals, Signal

# Files that can carry logic worth reviewing for security/performance.
CODE_LANGS = {
    "python", "javascript", "typescript", "go", "java", "ruby", "rust", "sql", "php", "c", "cpp",
}
# Config formats can still carry security posture (DEBUG=True, CORS, ALLOWED_HOSTS).
CONFIG_LANGS = {"yaml", "toml", "config", "json", "env"}


@dataclass(frozen=True)
class Rule:
    name: str
    weight: float
    pattern: re.Pattern
    note: str


def _r(name: str, weight: float, pattern: str, note: str, flags=re.I) -> Rule:
    return Rule(name, weight, re.compile(pattern, flags), note)


# --------------------------------------------------------------- security rules
# Weight >= 2.0 on its own is enough to fire the reviewer outright.
SECURITY_RULES: list[Rule] = [
    _r("sql.string_built_query", 2.0,
       r"(execute|executemany|raw|cursor\.\w+)\s*\(\s*(f[\"']|[\"'].*?[\"']\s*[%+])",
       "SQL query assembled by string formatting/concatenation"),
    _r("sql.raw_statement", 1.25,
       r"\b(select\s+.+\s+from|insert\s+into|update\s+\w+\s+set|delete\s+from|drop\s+table)\b",
       "raw SQL statement in the diff"),
    _r("shell.injection", 2.0,
       r"(os\.system|os\.popen|subprocess\.\w+\([^)]*shell\s*=\s*True|child_process\.exec\()",
       "shell invocation that can be injected into"),
    _r("code.dynamic_eval", 2.0,
       r"(?<![\w.])(eval|exec)\s*\(|\bnew\s+Function\s*\(",
       "dynamic code execution"),
    _r("deser.unsafe", 2.0,
       r"(pickle\.loads?|marshal\.loads|yaml\.load\s*\((?!.*Safe)|jsonpickle\.decode)",
       "unsafe deserialisation of untrusted data"),
    _r("tls.verification_disabled", 2.0,
       r"(verify\s*=\s*False|rejectUnauthorized\s*:\s*false|_create_unverified_context|InsecureRequestWarning)",
       "TLS certificate verification disabled"),
    _r("crypto.weak", 1.5,
       r"(hashlib\.(md5|sha1)|\bMD5\b|\bSHA1\b|DES\.new|MODE_ECB|random\.(random|randint)\s*\([^)]*\)\s*.{0,20}(token|secret|password))",
       "weak or non-cryptographic primitive used for security"),
    _r("authz.jwt", 1.5,
       r"(jwt\.(decode|encode)|verify_signature|algorithms\s*=|\balg\b\s*[:=]\s*[\"']none[\"'])",
       "JWT handling / signature verification"),
    _r("secret.hardcoded", 1.5,
       r"(api[_-]?key|secret[_-]?key|password|passwd|access[_-]?token|private[_-]?key)\s*[:=]\s*[\"'][^\"']{8,}[\"']",
       "credential-looking literal committed in code"),
    _r("cors.wildcard", 1.5,
       r"(allow_origins\s*=\s*\[?\s*[\"']\*|Access-Control-Allow-Origin[\"']?\s*[:,]\s*[\"']\*|cors\(\s*\)|origin\s*:\s*[\"']\*)",
       "CORS configured to allow any origin"),
    _r("config.debug_exposed", 1.5,
       r"(DEBUG\s*[:=]\s*True|ALLOWED_HOSTS\s*[:=]\s*\[\s*[\"']\*|app\.run\([^)]*debug\s*=\s*True|0\.0\.0\.0)",
       "debug/permissive runtime configuration"),
    _r("path.traversal", 1.5,
       r"(open\s*\(\s*[^)\"']*\b(request|params|argv|user|input)\b|os\.path\.join\s*\([^)]*\b(request|params|user_)\b|\.\./)",
       "filesystem path built from caller-controlled input"),
    _r("input.untrusted", 1.0,
       r"(request\.(args|form|json|data|body|GET|POST|query|params|cookies|headers)|req\.(body|query|params)|(?<![\w.])input\s*\(|os\.environ\[)",
       "reads caller-controlled input"),
    _r("auth.flow", 1.0,
       r"\b(login|logout|signin|authenticate|authorize|is_admin|is_staff|has_perm|permission|session\[|set_cookie|current_user|password_hash|check_password)\b",
       "authentication / authorisation logic"),
    _r("net.outbound", 1.0,
       r"\b(requests\.(get|post|put|delete|patch)|httpx\.|urlopen|urllib\.request|aiohttp\.|fetch\s*\(|axios\.)",
       "outbound network call"),
    _r("db.access", 0.75,
       r"(cursor\.execute|session\.(query|execute|add|commit)|\.objects\.(filter|get|all)|db\.(session|execute|query)|createConnection|psycopg2|sqlalchemy)",
       "database access"),
]

# path -> security weight
SECURITY_PATH_RULES: list[Rule] = [
    _r("path.auth", 1.5, r"(auth|login|signin|session|token|jwt|password|credential|crypt|secur|permission|acl|rbac|middleware)", "security-sensitive path"),
    _r("path.data", 0.75, r"(models?|migrations?|schema|database|db|repositor|dao|sql|store)", "data-layer path"),
    _r("path.edge", 0.75, r"(api|routes?|views?|handlers?|controllers?|endpoints?|serializers?|server)", "request-handling path"),
]

# --------------------------------------------------------------- performance rules
PERF_RULES: list[Rule] = [
    _r("perf.blocking_sleep", 1.0, r"time\.sleep\s*\(|await\s+asyncio\.sleep\s*\(\s*[1-9]", "blocking sleep on a hot path"),
    _r("perf.nested_comprehension", 1.0, r"\[[^\]]*\bfor\b[^\]]*\bfor\b[^\]]*\]", "nested comprehension"),
    _r("perf.full_scan", 1.0, r"(\.objects\.all\(\)|SELECT\s+\*\s+FROM|\.find\(\{\s*\}\)|fetchall\(\))", "unbounded fetch of a whole table/collection"),
    _r("perf.algo_keyword", 0.5, r"\b(sort|sorted|bisect|permutation|combination|matrix|dfs|bfs|traverse|memo|cache|dedup|distance|fib)\w*\b", "algorithmic code"),
    _r("perf.deepcopy", 1.0, r"(copy\.deepcopy|JSON\.parse\s*\(\s*JSON\.stringify)", "deep copy on a hot path"),
]

PERF_PATH_RULES: list[Rule] = [
    _r("path.hot", 0.5, r"(cache|worker|batch|pipeline|ingest|index|search|scheduler|task|job|query)", "throughput-sensitive path"),
]

# Statements that make a loop body expensive (N+1 queries and friends).
_IN_LOOP_EXPENSIVE = re.compile(
    r"(cursor\.execute|session\.(query|execute)|\.objects\.(filter|get|all)|\.query\(|SELECT\s|"
    r"requests\.(get|post)|httpx\.|urlopen|fetch\s*\(|await\s+\w+\.(get|find|fetch)|open\s*\()",
    re.I,
)
_LOOP_START = re.compile(r"^\s*(for\s|while\s|for\s*\(|while\s*\(|\.forEach\s*\(|\.map\s*\()")
_DEF = re.compile(r"^\s*(?:async\s+)?(?:def|function)\s+(\w+)|^\s*(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s*)?\(")


def _indent(text: str) -> int:
    return len(text) - len(text.lstrip(" \t"))


def _new_side(f: DiffFile) -> list[tuple[int | None, str, bool]]:
    """[(new_lineno, text, is_added)] for the post-change view of the file."""
    out: list[tuple[int | None, str, bool]] = []
    for h in f.hunks:
        for ln in h.lines:
            if ln.tag in ("add", "ctx"):
                out.append((ln.new_lineno, ln.text, ln.tag == "add"))
    return out


def _structural_perf_signals(f: DiffFile) -> list[Signal]:
    """Indent-scan for nested loops and expensive calls inside loops.

    Only fires when the *offending* line was actually added — otherwise every diff
    that touches a file containing a pre-existing loop would light up.
    """
    sigs: list[Signal] = []
    lines = _new_side(f)
    loop_stack: list[int] = []   # indents of currently-open loops

    for lineno, text, added in lines:
        if not text.strip() or text.lstrip().startswith(("#", "//", "*")):
            continue
        ind = _indent(text)
        while loop_stack and ind <= loop_stack[-1]:
            loop_stack.pop()

        in_loop = bool(loop_stack)
        is_loop = bool(_LOOP_START.match(text))

        if is_loop:
            if in_loop and added:
                sigs.append(Signal(
                    kind="performance", rule="perf.nested_loop", weight=2.0,
                    file=f.path, line=lineno,
                    evidence=f"loop nested inside another loop: {text.strip()[:90]}",
                ))
            elif added:
                sigs.append(Signal(
                    kind="performance", rule="perf.loop_added", weight=0.5,
                    file=f.path, line=lineno, evidence=text.strip()[:90],
                ))
            loop_stack.append(ind)
            continue

        if in_loop and added and _IN_LOOP_EXPENSIVE.search(text):
            sigs.append(Signal(
                kind="performance", rule="perf.io_in_loop", weight=2.0,
                file=f.path, line=lineno,
                evidence=f"I/O or query inside a loop (N+1): {text.strip()[:90]}",
            ))
        if in_loop and added and re.search(r"\w+\s*\+=\s*(?![\d.])", text) and re.search(r"[\"']|\[", text):
            sigs.append(Signal(
                kind="performance", rule="perf.accumulate_in_loop", weight=1.0,
                file=f.path, line=lineno,
                evidence=f"quadratic accumulation in loop: {text.strip()[:90]}",
            ))
        if in_loop and added and re.search(r"\bin\s+(\w*list|\w+s)\b(?!\s*:)", text) and " for " not in text:
            sigs.append(Signal(
                kind="performance", rule="perf.membership_in_loop", weight=1.0,
                file=f.path, line=lineno,
                evidence=f"linear membership test inside a loop: {text.strip()[:90]}",
            ))
    return sigs


def _recursion_signals(f: DiffFile) -> list[Signal]:
    """A function added in this diff that calls itself."""
    sigs: list[Signal] = []
    added = [(ln.new_lineno, ln.text) for ln in f.added_lines]
    names: dict[str, int | None] = {}
    for lineno, text in added:
        m = _DEF.match(text)
        if m:
            names[(m.group(1) or m.group(2))] = lineno
    for name, def_line in names.items():
        if not name:
            continue
        for lineno, text in added:
            if lineno == def_line:
                continue
            if re.search(rf"(?<![\w.]){re.escape(name)}\s*\(", text):
                sigs.append(Signal(
                    kind="performance", rule="perf.recursion", weight=1.5,
                    file=f.path, line=lineno,
                    evidence=f"{name}() calls itself: {text.strip()[:90]}",
                ))
                break
    return sigs


def _apply(rules: list[Rule], kind: str, f: DiffFile) -> list[Signal]:
    sigs: list[Signal] = []
    seen: set[str] = set()
    for ln in f.added_lines:
        for rule in rules:
            if rule.name in seen:
                continue
            if rule.pattern.search(ln.text):
                seen.add(rule.name)
                sigs.append(Signal(
                    kind=kind, rule=rule.name, weight=rule.weight, file=f.path,
                    line=ln.new_lineno, evidence=f"{rule.note}: {ln.text.strip()[:90]}",
                ))
    return sigs


def _apply_path(rules: list[Rule], kind: str, f: DiffFile) -> list[Signal]:
    sigs: list[Signal] = []
    for rule in rules:
        if rule.pattern.search(f.path):
            sigs.append(Signal(kind=kind, rule=rule.name, weight=rule.weight,
                               file=f.path, evidence=rule.note))
    return sigs


def compute_signals(files: list[DiffFile]) -> RoutingSignals:
    sec: list[Signal] = []
    perf: list[Signal] = []
    langs: set[str] = set()

    for f in files:
        langs.add(f.language)
        if f.is_binary or f.is_deleted:
            continue
        is_code = f.language in CODE_LANGS
        is_conf = f.language in CONFIG_LANGS

        if is_code or is_conf:
            sec += _apply(SECURITY_RULES, "security", f)
            sec += _apply_path(SECURITY_PATH_RULES, "security", f)
        if is_code:
            perf += _apply(PERF_RULES, "performance", f)
            perf += _apply_path(PERF_PATH_RULES, "performance", f)
            perf += _structural_perf_signals(f)
            perf += _recursion_signals(f)

    # A path signal alone is not evidence of risk - a docstring edit in auth/ should
    # not trigger a security audit. Require at least one content signal to keep it.
    if not any(s.rule.startswith(("sql.", "shell.", "code.", "deser.", "tls.", "crypto.",
                                  "authz.", "secret.", "cors.", "config.", "path.traversal",
                                  "input.", "auth.flow", "net.", "db.")) for s in sec):
        sec = []
    if not any(not s.rule.startswith("path.") for s in perf):
        perf = []

    return RoutingSignals(
        security=sec,
        performance=perf,
        touched_paths=[f.path for f in files],
        languages=sorted(langs),
        loc_added=sum(f.loc_added for f in files),
        loc_removed=sum(f.loc_removed for f in files),
    )
