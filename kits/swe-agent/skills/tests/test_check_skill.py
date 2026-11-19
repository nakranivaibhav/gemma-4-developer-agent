"""Tests for the check skill (kits/swe-agent/skills/check): run the scripts on a throwaway git repo."""
import os
import subprocess
import sys

import pytest

SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "check", "scripts")

MOD = "def add(a, b):\n    return a - b\n\n\ndef neg(x):\n    return -x\n"
TEST = ("from pkg.calc import add, neg\n\n\ndef test_neg():\n    assert neg(2) == -2\n\n\n"
        "def test_add_zero():\n    assert add(0, 0) == 0\n\n\ndef test_old_bug():\n    assert add(1, 1) == 2\n")


def git(root, *a):
    subprocess.run(["git", *a], cwd=root, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "workspace"
    (root / "pkg").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "pkg" / "__init__.py").write_text("")
    (root / "pkg" / "calc.py").write_text(MOD)
    (root / "tests" / "test_calc.py").write_text(TEST)
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    return root


def run(root, script, *args):
    env = {**os.environ, "CHECK_ROOT": str(root), "PYTHONPATH": str(root)}
    p = subprocess.run([sys.executable, os.path.join(SCRIPTS, script), *args], cwd="/", env=env,
                       capture_output=True, text=True, timeout=120)
    return p.stdout + p.stderr


def edit(root, old, new):
    f = root / "pkg" / "calc.py"
    f.write_text(f.read_text().replace(old, new))


def test_repro_before_edit_shows_current_behaviour(repo):
    out = run(repo, "repro.py", "--code", "from pkg.calc import add\nprint(add(1, 1))")
    assert "No edit on disk yet" in out and "0" in out


def test_repro_after_good_edit_shows_before_and_after(repo):
    edit(repo, "return a - b", "return a + b")
    out = run(repo, "repro.py", "--code", "from pkg.calc import add\nprint(add(1, 1))")
    assert "BEFORE your edit" in out and "AFTER your edit" in out and "CHANGED" in out
    assert "return a + b" in (repo / "pkg" / "calc.py").read_text()     # edit restored


def test_repro_after_edit_elsewhere_says_same(repo):
    edit(repo, "return -x", "return -1 * x")
    out = run(repo, "repro.py", "--snippet", "from pkg.calc import add\nprint(add(1, 1))")
    assert "SAME output" in out
    assert "return -1 * x" in (repo / "pkg" / "calc.py").read_text()


def test_repro_reads_a_script_file(repo, tmp_path):
    s = tmp_path / "r.py"
    s.write_text("from pkg.calc import add\nprint(add(2, 2))\n")
    out = run(repo, "repro.py", "--file", str(s))
    assert "No edit on disk yet" in out


def test_tests_separates_broken_from_already_failing(repo):
    edit(repo, "return -x", "return x")                 # breaks test_neg; test_old_bug failed before
    out = run(repo, "tests.py")
    assert "tests/test_calc.py" in out
    assert "1 test(s) FAIL because of your edit" in out and "test_neg" in out
    assert "Already failing before your edit" in out
    assert "return x" in (repo / "pkg" / "calc.py").read_text()


def test_tests_good_edit_breaks_nothing(repo):
    edit(repo, "return a - b", "return a + b")
    out = run(repo, "tests.py")
    assert "RESULT: no failing test" in out


def test_tests_without_edit_asks_for_one(repo):
    assert "No changed source file yet" in run(repo, "tests.py")


def test_untracked_files_survive(repo):
    (repo / "pkg" / "new.py").write_text("X = 1\n")
    edit(repo, "return -x", "return x")
    run(repo, "tests.py")
    assert (repo / "pkg" / "new.py").read_text() == "X = 1\n"
    assert "return x" in (repo / "pkg" / "calc.py").read_text()


def test_intent_to_add_and_deleted_files(repo):
    (repo / "pkg" / "extra.py").write_text("Y = 2\n")
    git(repo, "add", "-N", ".")                          # what get_status / submit_patch do in the sandbox
    edit(repo, "return a - b", "return a + b")
    out = run(repo, "repro.py", "--code", "from pkg.calc import add\nprint(add(1, 1))")
    assert "BEFORE your edit" in out and "CHANGED" in out
    assert (repo / "pkg" / "extra.py").read_text() == "Y = 2\n"
    assert "return a + b" in (repo / "pkg" / "calc.py").read_text()
    (repo / "pkg" / "__init__.py").unlink()
    run(repo, "repro.py", "--code", "print(1)")
    assert not (repo / "pkg" / "__init__.py").exists()
