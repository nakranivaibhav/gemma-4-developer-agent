"""Save the current change in /workspace as one attempt, then put the workspace back to the original code.
args: label = the attempt's name (1, 2, ...). Saved under /tmp/swegemma_tries (outside the graded tree)."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run_skill_script uses runpy from a temp dir
from common import base, opts, sh

DIR = os.environ.get("TRIES_DIR", "/tmp/swegemma_tries")
# attempt 1 longer than this (wall seconds, which run above Kaggle-s under local concurrency): no attempt 2.
# Attempt 1 is already submitted, so a cut during attempt 2 still grades attempt 1.
SKIP_AFTER_S = float(os.environ.get("TRIES_SKIP_AFTER_S", "300"))


def started():
    """When this attempt started: the last save, else the commit the harness made right before the task began."""
    try:
        return float(open(os.path.join(DIR, "mark")).read())
    except (OSError, ValueError):
        rc, out = sh(f"git log -1 --format=%ct {base()}")
        return float(out.strip()) if rc == 0 and out.strip().isdigit() else time.time()


def reset(b):
    sh(f"git reset -q --hard {b}")
    sh("git clean -fdq")   # untracked files the attempt made; ignored and excluded files (.adk_exec_*) stay


def main(argv):
    label = str(opts(argv).get("label", "")).strip() or "x"
    os.makedirs(DIR, exist_ok=True)
    b, now = base(), time.time()
    seconds = round(now - started())
    sh("git add -N .")
    _, diff = sh(f"git diff --binary {b} --", timeout=60)
    _, names = sh(f"git diff --name-only {b} --")
    sh("git reset -q")
    files = [f for f in names.splitlines() if f]
    with open(os.path.join(DIR, f"try_{label}.diff"), "w") as h:
        h.write(diff)
    meta = {"label": label, "seconds": seconds, "files": files,
            "lines": sum(1 for l in diff.splitlines() if l[:1] in "+-" and l[:3] not in ("+++", "---"))}
    with open(os.path.join(DIR, f"try_{label}.json"), "w") as h:
        json.dump(meta, h)
    reset(b)
    with open(os.path.join(DIR, "mark"), "w") as h:
        h.write(str(time.time()))
    left = sh(f"git status --porcelain --untracked-files=normal")[1].strip()
    what = (f"Saved attempt {label}: {meta['lines']} changed lines in {', '.join(files[:4]) or 'no file'}"
            if diff.strip() else f"Attempt {label} changed nothing")
    print(f"{what}; it took {seconds} s. The workspace is back to the original code"
          + ("." if not left else f" (still differs: {left[:200]})."))
    if label == "1" and seconds > SKIP_AFTER_S:
        print(f"Attempt 1 took over {int(SKIP_AFTER_S)} s: skip attempt 2. Next: run scripts/pick.py, then submit_patch.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
