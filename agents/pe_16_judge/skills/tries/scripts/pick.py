"""Check every saved attempt (/tmp/swegemma_tries/try_*.diff) on the original code: does it apply, do the changed
Python files compile, which existing tests near the changed files it breaks. Then apply the best one to /workspace:
applies and compiles, then the judge's pick when both orders of the judge agree (vote_12, vote_21), then fewest
broken tests, then the attempt that took the least time."""
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run_skill_script uses runpy from a temp dir
from common import PY, ROOT, base, sh, use_workspace_code
from tests import changed_sources, find_tests, run_tests

DIR = os.environ.get("TRIES_DIR", "/tmp/swegemma_tries")
BUDGET_S = float(os.environ.get("TRIES_PICK_BUDGET_S", "200"))   # stop running tests after this; rank on the rest
TEST_S = int(os.environ.get("TRIES_TEST_S", "45"))


def reset(b):
    sh(f"git reset -q --hard {b}")
    sh("git clean -fdq")


def apply(path):
    rc, out = sh(f"git apply --binary --whitespace=nowarn {path}")
    return rc == 0, out


def main():
    t0, b = time.time(), base()
    tries = []
    for d in sorted(glob.glob(os.path.join(DIR, "try_*.diff"))):
        meta = {}
        try:
            meta = json.load(open(d[:-5] + ".json"))
        except (OSError, ValueError):
            pass
        if open(d).read().strip():
            tries.append({"path": d, "label": meta.get("label", os.path.basename(d)), "seconds": meta.get("seconds", 1e9)})
    if not tries:
        print("No saved attempt changed anything. Nothing applied.")
        return 0
    use_workspace_code()
    original = {}
    for t in tries:
        reset(b)
        ok, out = apply(t["path"])
        t["applies"] = ok
        if not ok:
            t["broken"], t["compiles"] = 99, False
            continue
        py = [f for f in changed_sources() if f.endswith(".py") and os.path.exists(os.path.join(ROOT, f))]
        rc, _ = sh(f"{PY} -m py_compile " + " ".join(py), timeout=60) if py else (0, "")
        t["compiles"] = rc == 0
        t["broken"], t["tested"] = 0, []
        if time.time() - t0 < BUDGET_S:
            files = find_tests(py)
            if files:
                _, now, _, _ = run_tests(files, None, limit=TEST_S)
                key = tuple(files)
                if key not in original:
                    reset(b)
                    _, original[key], _, _ = run_tests(files, None, limit=TEST_S)
                t["broken"], t["tested"] = len(now - original[key]), files
    reset(b)
    votes = []
    for o in ("12", "21"):
        try:
            votes.append(open(os.path.join(DIR, f"vote_{o}")).read().strip())
        except OSError:
            votes.append("")
    judged = votes[0] if votes[0] and votes[0] == votes[1] else ""
    for t in tries:
        t["judge"] = os.path.basename(t["path"])[4:-5] == judged
    tries.sort(key=lambda t: (not t["applies"], not t["compiles"], not t["judge"], t["broken"], t["seconds"]))
    print(f"judge: order 12 picked attempt {votes[0] or '-'}, order 21 picked attempt {votes[1] or '-'}"
          + (f" -> both agree on attempt {judged}" if judged else " -> no agreement, judge not used"))
    for t in tries:
        print(f"attempt {t['label']}: applies {t['applies']}, compiles {t.get('compiles')}, "
              f"tests broken {t['broken'] if t['applies'] else '-'} (ran {', '.join(t.get('tested') or []) or 'none'}), "
              f"{t['seconds']} s, judge {'yes' if t['judge'] else 'no'}")
    best = tries[0]
    ok, out = apply(best["path"]) if best["applies"] else (False, "")
    print(f"Applied attempt {best['label']} to /workspace. Next: submit_patch." if ok
          else "No attempt could be applied; the workspace is the original code.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
