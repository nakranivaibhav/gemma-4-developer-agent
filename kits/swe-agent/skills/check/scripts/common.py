"""Shared helpers for the check skill: run a command in /workspace, and run something on the ORIGINAL code
(changed files put back to HEAD for one run, then your versions restored exactly). Standard library only."""
import os
import shlex
import shutil
import subprocess
import sys

ROOT = os.environ.get("CHECK_ROOT", "/workspace")   # env only for the unit tests
PY = "python" if shutil.which("python") else shlex.quote(sys.executable)   # the repo env's python in the sandbox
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
        p = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, timeout=timeout,
                           env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"") if isinstance(e.stdout, bytes) else (e.stdout or "").encode()
        return 124, out.decode("utf-8", "replace") + f"\n[timed out after {timeout} s]"


def clip(text, n):
    text = text.strip()
    return text if len(text) <= n else text[: n // 2] + f"\n... [{len(text) - n} chars cut] ...\n" + text[-n // 2:]


def changed_tracked():
    """Files that exist at HEAD and differ from it now (deleted ones included)."""
    _, out = sh("git diff --name-only --diff-filter=MD HEAD --")
    return [f for f in out.splitlines() if f]


def has_edits():
    return bool(changed_tracked())


def on_original(fn):
    """Run fn() with every changed tracked file put back to HEAD, then restore your versions byte for byte.
    New files stay as they are. No git stash (it trips on intent-to-add entries). Returns (fn's result, warning)."""
    saved = {}
    for f in changed_tracked():
        path = os.path.join(ROOT, f)
        saved[f] = open(path, "rb").read() if os.path.exists(path) else None
    if not saved:
        return fn(), ""
    rc, msg = sh("git checkout HEAD -- " + " ".join(shlex.quote(f) for f in saved))
    try:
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
    if rc != 0:
        return None, "could not put the original files back (git checkout failed); the original code was not run"
    return result, ("WARNING: could not restore " + ", ".join(bad)) if bad else ""
