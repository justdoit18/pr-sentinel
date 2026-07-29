"""The grounding check is the project's core safety claim, so it gets real tests."""
from pr_sentinel.diff.parser import build_valid_lines, parse_diff
from pr_sentinel.state import Finding
from pr_sentinel.verify.grounding import verify_findings

DIFF = """diff --git a/app/api/users.py b/app/api/users.py
--- a/app/api/users.py
+++ b/app/api/users.py
@@ -20,2 +20,4 @@ def get_user(request):
     uid = request.args.get("id")
+    cur.execute(f"SELECT * FROM users WHERE id = {uid}")
+    return cur.fetchone()
"""

FILES = parse_diff(DIFF)
VALID = build_valid_lines(FILES)


def _f(**kw):
    base = dict(reviewer="security", file="app/api/users.py", line=21, title="t", detail="d")
    base.update(kw)
    return Finding(**base)


def test_real_line_is_kept():
    kept, dropped = verify_findings([_f()], FILES, VALID)
    assert len(kept) == 1 and kept[0].grounded and not dropped


def test_line_outside_the_diff_is_rejected():
    kept, dropped = verify_findings([_f(line=999)], FILES, VALID)
    assert not kept and "not in the diff" in dropped[0].drop_reason


def test_file_not_in_the_diff_is_rejected():
    kept, dropped = verify_findings([_f(file="app/other.py")], FILES, VALID)
    assert not kept and "not in this diff" in dropped[0].drop_reason


def test_basename_only_citation_is_recovered():
    kept, _ = verify_findings([_f(file="users.py")], FILES, VALID)
    assert kept and kept[0].file == "app/api/users.py"


def test_quoted_code_that_is_not_there_is_rejected():
    bad = _f(detail="the call `os.system(payload)` is unsafe")
    kept, dropped = verify_findings([bad], FILES, VALID)
    assert not kept and "quotes code not present" in dropped[0].drop_reason


def test_quoted_code_that_is_there_survives():
    good = _f(detail="`cur.execute(f\"SELECT * FROM users WHERE id = {uid}\")` interpolates input")
    kept, _ = verify_findings([good], FILES, VALID)
    assert kept and kept[0].grounded


def test_file_level_finding_is_kept_but_capped():
    kept, _ = verify_findings([_f(line=None, confidence=0.99)], FILES, VALID)
    assert kept[0].grounded and kept[0].confidence <= 0.6
