"""The `retry-edit` skill script (agents/e4b_pe_r7/skills/retry-edit/scripts/apply.py) on small scratch folders."""
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[3] / "agents/e4b_pe_r7/skills/retry-edit/scripts/apply.py"
pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="the e4b_pe_r7 agent folder is not in this checkout")

MOD = '''import os


def area(width, height):
    """Area of a rectangle."""
    if width < 0 or height < 0:
        raise ValueError("negative side")
    return width + height


class Shape:
    def scale(self, k):
        total = 0
        for i in range(k):
            total += i
        return total
'''
EDIT = "# file: pkg/mod.py\n<<<<<<< SEARCH\n%s\n=======\n%s\n>>>>>>> REPLACE\n"


def run(root, edit, name="_edit.txt"):
    (root / "pkg").mkdir(exist_ok=True)
    if not (root / "pkg/mod.py").exists():
        (root / "pkg/mod.py").write_text(MOD)
    if edit is not None:
        (root / name).write_text(edit)
    out = subprocess.run([sys.executable, str(SCRIPT)], cwd=root, capture_output=True, text=True, timeout=60).stdout
    assert not (root / name).exists()                       # never left in the patch
    return out, (root / "pkg/mod.py").read_text()


def test_exact_lines_are_replaced(tmp_path):
    out, text = run(tmp_path, EDIT % ("    return width + height", "    return width * height"))
    assert out.startswith("APPLIED: lines 8-8 replaced.") and text == MOD.replace("width + height", "width * height")


def test_misquoted_search_line_still_finds_the_block(tmp_path):
    # the comparison and the message are quoted wrongly; the last line carries the change
    old = '    if width < 0 or height <= 0:\n        raise ValueError("negative sides")\n    return width + height'
    new = '    if width < 0 or height <= 0:\n        raise ValueError("negative sides")\n    return width * height'
    out, text = run(tmp_path, EDIT % (old, new))
    assert out.startswith("APPLIED: lines 6-8 replaced.")
    assert text == MOD.replace("width + height", "width * height")       # the misquoted context kept the file's real text


def test_wrong_indentation_is_shifted_to_the_file(tmp_path):
    out, text = run(tmp_path, EDIT % ("total = 0\nfor i in range(k):\n    total += i", "total = 1\nfor i in range(k):\n    total *= i"))
    assert out.startswith("APPLIED")
    assert "        total = 1\n        for i in range(k):\n            total *= i\n        return total\n" in text


def test_other_marker_words_work(tmp_path):
    edit = "file: pkg/mod.py\nOLD:\n    return width + height\nNEW:\n    return width * height\n"
    out, text = run(tmp_path, edit)
    assert out.startswith("APPLIED") and "width * height" in text


def test_refusals_leave_the_file_alone(tmp_path):
    for edit, want in (
            (EDIT % ("    return width + height", "    return (width * height"), "does not compile"),
            (EDIT % ("    completely_different(call)", "    x = 1"), "no SEARCH line is in the file"),
            (EDIT % ("    return width + height", "    return width + height"), "are the same"),
            (EDIT.replace("pkg/mod.py", "pkg/nope.py") % ("a", "b"), "no such file"),
            ("def area():\n    pass\n", "not in the right form"),
            (None, "there is no /workspace/_edit.txt")):
        out, text = run(tmp_path, edit)
        assert out.startswith("NOT APPLIED") and want in out, out
        assert text == MOD


def test_far_from_any_block_prints_the_exact_text(tmp_path):
    old = "    if width < 0 or height < 0:\n        do_something_else()\n    other = 5\n    more = 6\n    yet = 7"
    out, text = run(tmp_path, EDIT % (old, "    return 0"))
    assert "nothing in the file is close enough" in out and 'raise ValueError("negative side")' in out and text == MOD
