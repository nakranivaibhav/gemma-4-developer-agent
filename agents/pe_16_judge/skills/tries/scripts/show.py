"""Print the two saved attempts as Patch 1 and Patch 2 for the judge. args: order = "12" (attempt 1 shown first) or
"21" (attempt 2 shown first)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run_skill_script uses runpy from a temp dir
from common import clip, opts

DIR = os.environ.get("TRIES_DIR", "/tmp/swegemma_tries")
SHOW = int(os.environ.get("TRIES_SHOW_CHARS", "6000"))


def order_of(argv):
    o = "".join(c for c in str(opts(argv).get("order", "12")) if c in "12")
    return o if o in ("12", "21") else "12"


def main(argv):
    order = order_of(argv)
    diffs = {}
    for label in "12":
        try:
            diffs[label] = open(os.path.join(DIR, f"try_{label}.diff")).read().strip()
        except OSError:
            diffs[label] = ""
    if not diffs["1"] or not diffs["2"] or diffs["1"] == diffs["2"]:
        print("Nothing to compare (one attempt is empty, missing, or both are the same). Reply ANSWER: 1.")
        return 0
    for shown, label in zip("12", order):
        print(f"# Patch {shown}\n```diff\n{clip(diffs[label], SHOW)}\n```\n")
    print(f'Now decide, then call scripts/vote.py with args {{"order": "{order}", "answer": "1" or "2"}}.')
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
