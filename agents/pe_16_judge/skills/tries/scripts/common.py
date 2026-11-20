"""Shared helpers for the check skill: run a command in /workspace, and run something on the ORIGINAL code
(changed files put back to HEAD for one run, then your versions restored exactly). Standard library only."""
import os
import shlex
import shutil
import signal
import subprocess
import sys

ROOT = os.environ.get("CHECK_ROOT", "/workspace")   # env only for the unit tests
PY = "python" if shutil.which("python") else shlex.quote(sys.executable)   # the repo env's python in the sandbox
ROOTS = [ROOT]      # put first on PYTHONPATH for every command; use_workspace_code() adds a src-style folder
ALIASES = {"snippet": "code", "script": "code", "python": "code", "source": "code",
           "test": "files", "test_files": "files", "file": "files", "path": "files", "keyword": "k"}


def opts(argv):
    """--key value pairs from run_skill_script's args; common key aliases."""
    out, i = {}, 0
    while i < len(argv):
        a = str(argv[i])
        if a.startswith("--") and i + 1 < len(argv):
            k = a[2:].strip().strip("\"'")
            out[ALIASES.get(k, k)] = str(argv[i + 1])
            i += 2
        else:
            i += 1
    return out


def sh(cmd, timeout=60, cwd=ROOT):
    """(exit code, stdout+stderr) of a shell command; exit 124 on timeout."""
    try:
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
               "PYTHONPATH": os.pathsep.join(x for x in ROOTS + [os.environ.get("PYTHONPATH")] if x)}
        p = subprocess.run(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True, errors="replace", timeout=timeout, env=env)   # Python 3.6 too
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"") if isinstance(e.stdout, bytes) else (e.stdout or "").encode()
        return 124, out.decode("utf-8", "replace") + f"\n[timed out after {timeout} s]"


def clip(text, n):
    text = text.strip()
    return text if len(text) <= n else text[: n // 2] + f"\n... [{len(text) - n} chars cut] ...\n" + text[-n // 2:]


def base():
    """The commit the task started from: the harness tags it; HEAD moves if a commit was made since."""
    return "_swegemma_baseline" if sh("git rev-parse -q --verify _swegemma_baseline^{commit}")[0] == 0 else "HEAD"


def changed_tracked():
    """Files that exist at the base commit and differ from it now (deleted ones included)."""
    _, out = sh(f"git diff --name-only --diff-filter=MD {base()} --")
    return [f for f in out.splitlines() if f]


def new_files():
    """Python files that the base commit does not have (the harness's own .adk_exec_*.py wrapper left out)."""
    _, a = sh(f"git diff --name-only --diff-filter=A {base()} -- '*.py'")
    _, b = sh("git ls-files --others --exclude-standard -- '*.py'")
    return sorted({f for f in (a + b).splitlines() if f and not os.path.basename(f).startswith(".adk_exec_")})


def use_workspace_code():
    """Make python import the code in /workspace. Some task images have the package installed from another copy of
    the repo; with a src/ layout `import pkg` then runs that copy and never sees an edit made here. So the folder
    that holds the changed package (src/, lib/, ...) goes first on PYTHONPATH, next to the repo root."""
    tops = {"src"} if os.path.isdir(os.path.join(ROOT, "src")) else set()
    for f in changed_tracked() + new_files():
        parts = f.split("/")
        if f.endswith(".py") and len(parts) >= 3 and os.path.exists(os.path.join(ROOT, parts[0], parts[1], "__init__.py")) \
                and not os.path.exists(os.path.join(ROOT, parts[0], "__init__.py")):
            tops.add(parts[0])
    ROOTS[1:] = [os.path.join(ROOT, t) for t in sorted(tops)]


def has_edits():
    return bool(changed_tracked())


def _stop(signum, frame):
    raise SystemExit(128 + signum)


def on_original(fn):
    """Run fn() with every changed tracked file put back to the base commit, then restore your versions byte for
    byte. New files stay as they are. No git stash (it trips on intent-to-add entries). A copy of your versions is
    kept in /tmp/check_backup until they are back, and a TERM signal (the harness's timeout) restores them first.
    Returns (fn's result, warning)."""
    saved = {}
    for f in changed_tracked():
        path = os.path.join(ROOT, f)
        saved[f] = open(path, "rb").read() if os.path.exists(path) else None
    if not saved:
        return fn(), ""
    backup = "/tmp/check_backup"
    shutil.rmtree(backup, ignore_errors=True)
    for f, data in saved.items():
        if data is not None:
            os.makedirs(os.path.dirname(os.path.join(backup, f)), exist_ok=True)
            with open(os.path.join(backup, f), "wb") as h:
                h.write(data)
    old = {sig: signal.signal(sig, _stop) for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
    rc = 1
    try:
        rc, _ = sh(f"git checkout {base()} -- " + " ".join(shlex.quote(f) for f in saved))
        result = fn() if rc == 0 else None
    finally:
        bad = []
        for f, data in saved.items():
            path = os.path.join(ROOT, f)
            try:
                if data is None:
                    if os.path.exists(path):
                        os.remove(path)
                else:
                    with open(path, "wb") as h:
                        h.write(data)
            except OSError:
                bad.append(f)
        sh("git reset -q -- " + " ".join(shlex.quote(f) for f in saved))    # checkout <commit> also staged them
        if not bad:
            shutil.rmtree(backup, ignore_errors=True)
        for sig, h in old.items():
            signal.signal(sig, h)
    if rc != 0:
        return None, "could not put the original files back (git checkout failed); the original code was not run"
    return result, (f"WARNING: could not restore {', '.join(bad)}; your versions are in {backup}") if bad else ""


def untracked():
    _, out = sh("git ls-files --others --exclude-standard")
    return {f for f in out.splitlines() if f}


def snapshot():
    """The workspace as it is now: your versions of the changed tracked files, and the untracked files."""
    files = {}
    for f in changed_tracked():
        path = os.path.join(ROOT, f)
        files[f] = open(path, "rb").read() if os.path.exists(path) else None
    return files, untracked()


def put_back(snap):
    """Undo what a test run did to the workspace (tests that rewrite their data files or leave files behind), so
    none of it lands in your patch. Your own edits are kept as they were."""
    files, others = snap
    for f in changed_tracked():
        if f not in files:
            sh(f"git checkout {base()} -- {shlex.quote(f)}")
            sh(f"git reset -q -- {shlex.quote(f)}")
    for f, data in files.items():
        path = os.path.join(ROOT, f)
        now = open(path, "rb").read() if os.path.exists(path) else None
        if now != data:
            if data is None:
                os.remove(path)
            else:
                with open(path, "wb") as h:
                    h.write(data)
    for f in untracked() - others:
        if not os.path.basename(f).startswith(".adk_exec_"):
            try:
                os.remove(os.path.join(ROOT, f))
            except OSError:
                pass
