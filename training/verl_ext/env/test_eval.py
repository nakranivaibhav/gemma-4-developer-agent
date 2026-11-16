"""kits/swe-agent/remote/box_eval.py on another frozen test set (default test_v5, docs/splits.md).

box_eval.py reads test_v4's four files from fixed paths. This runs the same code with the paths of
data/outside/<TEST>/ (<TEST>_kaggle.ids, <TEST>_kaggle.jsonl, <TEST>_outside.ids, <TEST>_outside.jsonl) and writes
the set's name into eval.json. Nothing else differs: same lanes, tries, clock, adapter checks and scoring.

usage: as box_eval.py, with env TEST (default test_v5); training/verl_ext/env/clock_eval.sh calls it when TEST is set.
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.path.abspath(__file__)).parents[3]
TEST = os.environ.get("TEST", "test_v5")


def main():
    stem = f"data/outside/{TEST}/{TEST}"
    files = {"KIDS": os.environ.get("KAGGLE_IDS", stem + "_kaggle.ids"), "KJSONL": stem + "_kaggle.jsonl",
             "OIDS": stem + "_outside.ids", "OJSONL": stem + "_outside.jsonl"}
    gone = [f for f in files.values() if not (ROOT / f).exists()]
    assert not gone, f"{TEST}: missing {gone}"
    spec = importlib.util.spec_from_file_location("box_eval", ROOT / "kits/swe-agent/remote/box_eval.py")
    box = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(box)
    for k, v in files.items():
        setattr(box, k, v)
    print(f"TEST_EVAL {TEST}: {files}", flush=True)
    out = ROOT / f"runs/rl/{sys.argv[3]}/eval_p0000/eval.json"
    try:
        box.main()
    finally:
        if out.exists():
            d = json.loads(out.read_text())
            d["test"] = TEST
            out.write_text(json.dumps(d))


if __name__ == "__main__":
    main()
