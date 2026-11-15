"""The static `check` skill script (agents/e4b_pe_r9/skills/check/scripts/check.py) on small scratch repositories."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[3] / "agents/e4b_pe_r9/skills/check/scripts/check.py"
pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="the e4b_pe_r9 agent folder is not in this checkout")

BASE = {"pkg/__init__.py": "", "pkg/util.py": "def helper(x):\n    return x\n\n\nLIMIT = 3\n",
        "pkg/mod.py": "import os\n\n\ndef area(w, h):\n    return w + h\n",
        "tests/test_mod.py": "def test_area():\n    assert True\n"}


def repo(tmp_path, files=BASE):
    for name, text in files.items():
        f = tmp_path / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
    for cmd in (["git", "init", "-q"], ["git", "add", "-A"], ["git", "commit", "-q", "-m", "base"]):
        subprocess.run(cmd, cwd=tmp_path, check=True, env=env)
    return tmp_path


def check(root, mod=None, test=None):
    for name, text in (("pkg/mod.py", mod), ("tests/test_mod.py", test)):
        if text is not None:
            (root / name).write_text(text)
    return subprocess.run([sys.executable, str(SCRIPT)], cwd=root, capture_output=True, text=True, timeout=60).stdout


def test_no_change_fails(tmp_path):
    out = check(repo(tmp_path))
    assert out.startswith("NO_CHANGE") and out.strip().endswith("CHECK_FAILED")


def test_clean_change_is_ok(tmp_path):
    out = check(repo(tmp_path), mod="import os\n\n\ndef area(w, h):\n    return w * h\n")
    assert "CHANGED: pkg/mod.py" in out and out.strip().endswith("CHECK_OK: call submit_patch now.")


def test_syntax_error_names_the_lines(tmp_path):
    out = check(repo(tmp_path), mod="import os\n\n\ndef area(w, h):\n    return (w * h\n")
    assert "SYNTAX_ERROR: pkg/mod.py line" in out and "| def area(w, h):" in out and "CHECK_FAILED" in out


def test_undefined_name_gets_its_import(tmp_path):
    root = repo(tmp_path)
    out = check(root, mod="import os\n\n\ndef area(w, h):\n    return helper(w) * min(h, LIMIT) + lenn(Optional) + re.sub\n")
    assert "UNDEFINED_NAME: `helper` is used in pkg/mod.py line 5" in out and "`from pkg.util import helper`" in out
    assert "`from pkg.util import LIMIT`" in out and "`from typing import Optional`" in out and "`import re`" in out
    assert "UNDEFINED_NAME: `lenn`" in out and "fix the spelling" in out and "`min`" not in out and "CHECK_FAILED" in out


def test_names_undefined_before_the_change_are_not_reported(tmp_path):
    files = dict(BASE, **{"pkg/mod.py": "def area(w, h):\n    return old_gap(w) + h\n"})
    out = check(repo(tmp_path, files), mod="def area(w, h):\n    return old_gap(w) * h\n")
    assert "UNDEFINED_NAME" not in out and "CHECK_OK" in out


def test_star_import_and_local_names_are_left_alone(tmp_path):
    out = check(repo(tmp_path), mod="from pkg.util import *\n\n\ndef area(w, h):\n    total = helper(w)\n"
                                             "    for i in range(h):\n        total += i\n    return [t for t in (total,)]\n")
    assert "UNDEFINED_NAME" not in out and "CHECK_OK" in out


def test_duplicate_test_file_and_stray_file(tmp_path):
    root = repo(tmp_path)
    (root / "scratch.py").write_text("x = 1\n")
    out = check(root, mod="import os\n\n\ndef area(w, h):\n    return w + h\n\n\ndef area(w, h):\n    return w * h\n",
                test="def test_area():\n    assert False\n")
    assert "DUPLICATE: `area` is defined 2 times in pkg/mod.py (lines 4, 8)" in out
    assert "TEST_FILE: tests/test_mod.py" in out and "STRAY_FILE: scratch.py" in out and "CHECK_FAILED" in out


def test_spec_list_fails_once_then_passes_and_is_deleted(tmp_path):
    root = repo(tmp_path)
    (root / "_spec.txt").write_text('- "negative side"\n`area`\n1. max_width\n')
    new = "import os\n\n\ndef area(w, h):\n    return w * h\n"
    out = check(root, mod=new)
    assert "NOT_IN_CHANGE" in out and "`negative side`, `max_width`" in out and "`area`" not in out.split("NOT_IN_CHANGE")[1]
    assert "CHECK_FAILED" in out and "STRAY_FILE" not in out and (root / "_spec.txt").exists()
    out = check(root)                                            # the same change again: a note, no longer blocking
    assert "NOT_IN_CHANGE" in out and "CHECK_OK" in out and not (root / "_spec.txt").exists()


def test_spec_list_fully_in_the_change_is_ok(tmp_path):
    root = repo(tmp_path)
    (root / "_spec.txt").write_text("negative side\n")
    out = check(root, mod='import os\n\n\ndef area(w, h):\n    if w < 0:\n        raise ValueError("negative side")\n    return w * h\n')
    assert "NOT_IN_CHANGE" not in out and "CHECK_OK" in out and not (root / "_spec.txt").exists()


def test_only_the_spec_file_is_no_change(tmp_path):
    root = repo(tmp_path)
    (root / "_spec.txt").write_text("negative side\n")
    assert check(root).startswith("NO_CHANGE")
