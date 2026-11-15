"""The `check` skill script (agents/e4b_pe_r2/skills/check/scripts/check.py) on small scratch repositories."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[3] / "agents/e4b_pe_r2/skills/check/scripts/check.py"
pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="the e4b_pe_r2 agent folder is not in this checkout")


def repo(tmp_path, files):
    for name, text in files.items():
        f = tmp_path / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
    for cmd in (["git", "init", "-q"], ["git", "add", "-A"], ["git", "commit", "-q", "-m", "base"]):
        subprocess.run(cmd, cwd=tmp_path, check=True, env=env)
    return tmp_path


def check(root):
    return subprocess.run([sys.executable, str(SCRIPT)], cwd=root, capture_output=True, text=True, timeout=120).stdout


BASE = {"pkg/__init__.py": "", "pkg/mod.py": "def area(w, h):\n    return w + h\n",
        "tests/test_mod.py": "from pkg.mod import area\n\n\ndef test_area():\n    assert area(2, 3) == 6\n"}


def test_no_change(tmp_path):
    out = check(repo(tmp_path, BASE))
    assert "NO_CHANGE" in out and out.strip().endswith("CHECK_FAILED")


def test_good_fix_runs_the_closest_test(tmp_path):
    r = repo(tmp_path, BASE)
    (r / "pkg/mod.py").write_text("def area(w, h):\n    return w * h\n")
    out = check(r)
    assert "TESTS: tests/test_mod.py passed" in out and "CHECK_OK" in out


def test_wrong_fix_shows_the_failing_test(tmp_path):
    r = repo(tmp_path, BASE)
    (r / "pkg/mod.py").write_text("def area(w, h):\n    return w - h\n")
    out = check(r)
    assert "TESTS: tests/test_mod.py FAILED" in out and "CHECK_OK" in out      # a test failure informs, it does not block


def test_syntax_error_blocks_and_names_the_line(tmp_path):
    r = repo(tmp_path, BASE)
    (r / "pkg/mod.py").write_text("def area(w, h):\n    return (w * h\n\ndef other():\n    pass\n")
    out = check(r)
    assert "SYNTAX_ERROR: pkg/mod.py" in out and "CHECK_FAILED" in out and "TESTS" not in out


def test_unused_new_function(tmp_path):
    r = repo(tmp_path, BASE)
    (r / "pkg/mod.py").write_text("def area(w, h):\n    return w * h\n\n\ndef perimeter(w, h):\n    return 2 * (w + h)\n")
    out = check(r)
    assert "UNUSED: new `perimeter`" in out and "CHECK_OK" in out
    (r / "pkg/__init__.py").write_text("from pkg.mod import perimeter\n")
    assert "UNUSED" not in check(r)


def test_duplicate_definition(tmp_path):
    r = repo(tmp_path, BASE)
    (r / "pkg/mod.py").write_text("def area(w, h):\n    return w * h\n\n\ndef area(w, h):\n    return w * h\n")
    out = check(r)
    assert "DUPLICATE: `area` is defined 2 times" in out and "CHECK_FAILED" in out


def test_test_file_and_stray_file(tmp_path):
    r = repo(tmp_path, BASE)
    (r / "pkg/mod.py").write_text("def area(w, h):\n    return w * h\n")
    (r / "tests/test_mod.py").write_text("def test_area():\n    assert True\n")
    (r / "repro.py").write_text("print(1)\n")
    out = check(r)
    assert "TEST_FILE: tests/test_mod.py" in out and "STRAY_FILE: repro.py" in out and "CHECK_FAILED" in out


def test_import_error_in_the_change(tmp_path):
    r = repo(tmp_path, BASE)
    (r / "pkg/mod.py").write_text("LIMIT = missing_name + 1\n\n\ndef area(w, h):\n    return w * h\n")
    out = check(r)
    assert "IMPORT_ERROR: `import pkg.mod`" in out and "CHECK_FAILED" in out


def test_test_file_found_by_mention_and_helpers_skipped(tmp_path):
    files = dict(BASE)
    del files["tests/test_mod.py"]
    files["tests/mod.py"] = "HELPER = 1\n"                                   # a helper named like the module: not a test
    files["tests/test_shapes.py"] = "from pkg.mod import area\n\n\ndef test_area():\n    assert area(2, 3) == 6\n"
    r = repo(tmp_path, files)
    (r / "pkg/mod.py").write_text("def area(w, h):\n    return w * h\n")
    out = check(r)
    assert "TESTS: tests/test_shapes.py passed" in out and "tests/mod.py" not in out


def test_no_test_file(tmp_path):
    files = dict(BASE)
    del files["tests/test_mod.py"]
    r = repo(tmp_path, files)
    (r / "pkg/mod.py").write_text("def area(w, h):\n    return w * h\n")
    assert "TESTS: no test file found" in check(r)


# --- the r4 check: the same script plus the model's own one-line test of the new behaviour (--code) ---
R4 = Path(__file__).parents[3] / "agents/e4b_pe_r4/skills/check/scripts/check.py"


def check4(root, code=None):
    cmd = [sys.executable, str(R4)] + (["--code", code] if code is not None else [])
    return subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=120).stdout


@pytest.mark.skipif(not R4.exists(), reason="the e4b_pe_r4 agent folder is not in this checkout")
def test_r4_behaviour_argument(tmp_path):
    r = repo(tmp_path, BASE)
    (r / "pkg/mod.py").write_text("def area(w, h):\n    return w * h\n")
    out = check4(r)
    assert "BEHAVIOUR: not tested" in out and "CHECK_FAILED" in out
    out = check4(r, "print(1)")
    assert "does not use the changed module (mod)" in out and "CHECK_FAILED" in out
    out = check4(r, "from pkg.mod import area; assert area(2, 3) == 6")
    assert "BEHAVIOUR: your code ran without error" in out and "TESTS: tests/test_mod.py passed" in out and "CHECK_OK" in out
    assert "YOUR CHANGE:" in out and "+    return w * h" in out and "-    return w + h" in out   # the diff, for the model's review
    out = check4(r, "from pkg.mod import area; assert area(2, 3) == 5")
    assert "BEHAVIOUR FAILED" in out and "AssertionError" in out and "CHECK_FAILED" in out and "YOUR CHANGE" not in out


@pytest.mark.skipif(not R4.exists(), reason="the e4b_pe_r4 agent folder is not in this checkout")
def test_r4_syntax_error_comes_before_behaviour(tmp_path):
    r = repo(tmp_path, BASE)
    (r / "pkg/mod.py").write_text("def area(w, h):\n    return (w * h\n")
    out = check4(r, "from pkg.mod import area; assert area(2, 3) == 6")
    assert "SYNTAX_ERROR" in out and "BEHAVIOUR" not in out and "CHECK_FAILED" in out
