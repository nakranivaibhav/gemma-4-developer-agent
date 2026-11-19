"""Tests for the check skill (kits/swe-agent/skills/check): run the scripts on a throwaway git repo."""
import os
import subprocess
import sys
import time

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
    assert "1 test(s) FAIL or ERROR because of your edit" in out and "test_neg" in out
    assert "Already failing or erroring before your edit (not your fault, ignore): 1" in out
    assert "Now: 2 failed, 1 passed" in out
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


BUG = "from pkg.calc import add\nprint(add(1, 1))"
SLOW_ON_ORIGINAL = "import time\nfrom pkg.calc import add\ntime.sleep(0 if add(1, 1) == 2 else 40)"


def test_repro_imports_the_repo_without_an_install(repo):
    env = {**os.environ, "CHECK_ROOT": str(repo)}
    env.pop("PYTHONPATH", None)                           # the snippet lives in /tmp: the repo root must be importable
    p = subprocess.run([sys.executable, os.path.join(SCRIPTS, "repro.py"), "--code", BUG], cwd="/", env=env,
                       capture_output=True, text=True)
    assert "No edit on disk yet" in p.stdout and "\n0" in p.stdout and "NOTE" not in p.stdout


def test_repro_repairs_escaped_newlines_and_fences(repo):
    assert "NOTE" not in run(repo, "repro.py", "--code", BUG.replace("\n", "\\n"))
    assert "NOTE" not in run(repo, "repro.py", "--code", "```python\n" + BUG + "\n```")


def test_repro_flags_a_broken_snippet(repo):
    edit(repo, "return a - b", "return a + b")
    out = run(repo, "repro.py", "--code", "from pkg.calc import nothing_here\nprint(1)")
    assert "SAME output" in out and "the snippet stops at its own line" in out and "ImportError" in out


def test_repro_same_error_with_moved_lines_is_same(repo):
    code = "from pkg.calc import boom\nboom()"
    f = repo / "pkg" / "calc.py"
    f.write_text(f.read_text() + "\n\ndef boom():\n    raise ValueError('bad value')\n")
    git(repo, "add", "-A")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "boom")
    f.write_text("# a comment that moves every line\n\n" + f.read_text())
    out = run(repo, "repro.py", "--code", code)
    assert "SAME output" in out and "the snippet stops" not in out


def test_repro_object_address_is_not_a_change(repo):
    edit(repo, "return -x", "return -1 * x")
    assert "SAME output" in run(repo, "repro.py", "--code", "print(object())")


def test_repro_uses_the_baseline_tag_after_a_commit(repo):
    git(repo, "tag", "_swegemma_baseline")
    edit(repo, "return a - b", "return a + b")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "the model committed its fix")
    out = run(repo, "repro.py", "--code", BUG)
    assert "BEFORE your edit" in out and "CHANGED" in out
    assert "return a + b" in (repo / "pkg" / "calc.py").read_text()
    assert subprocess.run(["git", "status", "--short"], cwd=repo, capture_output=True, text=True).stdout == ""


def test_repro_only_new_files(repo):
    (repo / "pkg" / "new.py").write_text("X = 1\n")
    out = run(repo, "repro.py", "--code", "from pkg.new import X\nprint(X)")
    assert "only adds new files (pkg/new.py)" in out


def test_edits_survive_a_timeout_kill(repo):
    edit(repo, "return a - b", "return a + b")
    env = {**os.environ, "CHECK_ROOT": str(repo)}
    p = subprocess.Popen(["timeout", "-k", "5s", "3", sys.executable, os.path.join(SCRIPTS, "repro.py"), "--code",
                          SLOW_ON_ORIGINAL], cwd="/", env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    time.sleep(1.5)
    assert "return a - b" in (repo / "pkg" / "calc.py").read_text()     # the kill lands while the original is in place
    p.communicate(timeout=60)                             # the harness stops a script the same way: TERM, KILL 5 s on
    assert p.returncode == 124
    assert "return a + b" in (repo / "pkg" / "calc.py").read_text()
    assert subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=repo).returncode == 0


def test_tests_ignores_the_harness_wrapper_file(repo):
    (repo / ".adk_exec_ab12cd34.py").write_text("print(1)\n")
    assert "No changed source file yet" in run(repo, "tests.py")


def test_tests_collection_error_from_before_is_not_blamed(repo):
    (repo / "tests" / "test_broken.py").write_text("import calc_does_not_exist\n\n\ndef test_x():\n    pass\n")
    git(repo, "add", "-A")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "a test file that cannot be imported")
    edit(repo, "return -x", "return x")
    out = run(repo, "tests.py", "--files", "tests/test_calc.py tests/test_broken.py")
    assert "1 test(s) FAIL or ERROR because of your edit" in out and "test_neg" in out
    assert "Already failing or erroring before your edit (not your fault, ignore): 2" in out


def test_tests_flaky_test_is_not_blamed(repo):
    flaky = ("import os\n\n\ndef test_flaky():\n    first = not os.path.exists('/tmp/check_flaky_seen')\n"
             "    open('/tmp/check_flaky_seen', 'w').close()\n    assert not first\n")
    (repo / "tests" / "test_flaky.py").write_text(flaky)          # fails only the first time it runs
    git(repo, "add", "-A")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "a flaky test")
    if os.path.exists("/tmp/check_flaky_seen"):
        os.remove("/tmp/check_flaky_seen")
    edit(repo, "return a - b", "return a + b")
    out = run(repo, "tests.py", "--files", "tests/test_flaky.py")
    os.remove("/tmp/check_flaky_seen")
    assert "broke no test here" in out and "passed when run again" in out


def test_tests_undoes_what_the_tests_wrote(repo):
    (repo / "tests" / "data.txt").write_text("original\n")
    (repo / "tests" / "test_writes.py").write_text(
        "import os\nHERE = os.path.dirname(__file__)\n\n\ndef test_w():\n"
        "    open(os.path.join(HERE, 'data.txt'), 'w').write('rewritten')\n"
        "    open(os.path.join(HERE, 'left_behind.txt'), 'w').write('x')\n")
    git(repo, "add", "-A")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "tests that write into the repo")
    edit(repo, "return a - b", "return a + b")
    (repo / "notes.py").write_text("MINE = 1\n")                # the model's own new file must stay
    run(repo, "tests.py", "--files", "tests/test_writes.py")
    assert (repo / "tests" / "data.txt").read_text() == "original\n"
    assert not (repo / "tests" / "left_behind.txt").exists()
    assert (repo / "notes.py").exists() and "return a + b" in (repo / "pkg" / "calc.py").read_text()


def test_src_layout_with_the_package_installed_from_another_copy(tmp_path):
    """Seen in real task images: `import pkg` resolves to the image's own checkout, not to /workspace/src."""
    root, stale = tmp_path / "workspace", tmp_path / "image_copy"
    for base in (root / "src", stale):
        (base / "lib2").mkdir(parents=True)
        (base / "lib2" / "__init__.py").write_text("def val():\n    return 'bug'\n")
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    (root / "src" / "lib2" / "__init__.py").write_text("def val():\n    return 'fixed'\n")
    env = {**os.environ, "CHECK_ROOT": str(root), "PYTHONPATH": str(stale)}
    p = subprocess.run([sys.executable, os.path.join(SCRIPTS, "repro.py"), "--code", "import lib2\nprint(lib2.val())"],
                       cwd="/", env=env, capture_output=True, text=True)
    assert "CHANGED" in p.stdout and "bug" in p.stdout and "fixed" in p.stdout
