"""Judge packets showing a train task's PR text (Kaggle's form), built as the PR texts arrive (2026-11-02).

usage: envs/judge/bin/python -I training/judge/pr_packets.py --ids-file F [--texts DIR] [--out DIR]
         [--follow /tmp/pr_fetch.done] [--done-marker /tmp/pr_packets.done]

For each id whose PR text exists (training/judge/fetch_pr_texts.py; http 200 and a title): the repo and diffs are
hard-linked / copied from the task's issue-text judge packet (/home/vaibhav/data/gemma4/judge/packets/<id>), and
TASK.md (written LAST, so a reader seeing it sees a complete packet) gets the PR text as the issue and no hints
(the agent never sees hints). Ids with no PR (http != 200, empty title) or no issue packet go to <out>/_skipped.tsv.
--follow: rescan every 20 s until that marker exists, then one last pass; then touch --done-marker (the judge's
--follow marker).
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

J = Path("/home/vaibhav/data/gemma4/judge")
sys.path.insert(0, str(Path(__file__).parent))
from build_packets import TASK_MD  # noqa: E402

REQUIRED = "The tests listed in REQUIRED_TESTS.txt (FAIL_TO_PASS: they fail before the fix and must pass after it)."


def build(i, texts, out, skipped):
    d, old, tf = out / i, J / "packets" / i, texts / f"{i}.json"
    if (d / "TASK.md").exists() or i in skipped or not tf.exists():
        return None
    t = json.loads(tf.read_text())
    if t["http"] != 200 or not t["title"].strip():
        return f"no_pr_http_{t['http']}"
    if not (old / "repo").exists():
        return "no_issue_packet"
    m = re.search(r"at commit ([0-9a-f]{7,40})", (old / "TASK.md").read_text())
    if not m:
        return "no_commit_in_issue_packet"
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "repo").exists():
        subprocess.run(["cp", "-al", str(old / "repo"), str(d / "repo")], check=True)
    for f in ("REFERENCE_FIX.diff", "TEST_CHANGES.diff", "REQUIRED_TESTS.txt"):
        if (old / f).exists():
            shutil.copy2(old / f, d / f)
    (d / "TASK.md").write_text(TASK_MD.format(id=i, repo=t["repo"], commit=m.group(1),
                                              issue=t["problem_statement"].strip(), hints="(none)", required=REQUIRED))
    return "built"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--texts", default=str(J / "pr/texts"))
    ap.add_argument("--out", default=str(J / "packets_pr"))
    ap.add_argument("--follow", default="")
    ap.add_argument("--done-marker", default="")
    a = ap.parse_args()
    texts, out = Path(a.texts), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    skip_f = out / "_skipped.tsv"
    skipped = dict(l.rstrip("\n").split("\t") for l in open(skip_f)) if skip_f.exists() else {}
    built = 0
    while True:
        final = not a.follow or Path(a.follow).exists()
        for i in ids:
            r = build(i, texts, out, skipped)
            if r == "built":
                built += 1
                if built % 100 == 0:
                    print(f"BUILT {built}", flush=True)
            elif r:
                skipped[i] = r
                with open(skip_f, "a") as fh:
                    fh.write(f"{i}\t{r}\n")
                print(f"SKIP {i} {r}", flush=True)
        if final:
            break
        time.sleep(20)
    ready = sum((out / i / "TASK.md").exists() for i in ids)
    print(f"PACKETS_DONE {ready} of {len(ids)} ready, {len(skipped)} skipped", flush=True)
    if a.done_marker:
        Path(a.done_marker).touch()


if __name__ == "__main__":
    main()
