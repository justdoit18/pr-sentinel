from pr_sentinel.diff.parser import build_valid_lines, parse_diff

DIFF = """diff --git a/app/x.py b/app/x.py
--- a/app/x.py
+++ b/app/x.py
@@ -10,3 +10,5 @@ def f():
     a = 1
-    b = 2
+    b = 3
+    c = 4
     return a
"""


def test_line_numbers_track_the_new_side():
    files = parse_diff(DIFF)
    assert len(files) == 1
    f = files[0]
    assert f.path == "app/x.py"
    assert f.language == "python"
    assert [ln.new_lineno for ln in f.added_lines] == [11, 12]
    assert f.loc_removed == 1


def test_valid_lines_includes_context_but_not_deletions():
    valid = build_valid_lines(parse_diff(DIFF))
    assert valid["app/x.py"] == {10, 11, 12, 13}


def test_new_file_diff_parses():
    files = parse_diff(
        "diff --git a/n.py b/n.py\nnew file mode 100644\n--- /dev/null\n+++ b/n.py\n"
        "@@ -0,0 +1,2 @@\n+import os\n+print(os)\n"
    )
    assert files[0].is_new and files[0].loc_added == 2
