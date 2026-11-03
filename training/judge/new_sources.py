"""Normalize new outside task sets (SWE-rebench-V2 python, Scale-SWE) to the SWE-rebench V1 columns, and draw a trial
sample (2026-11-01).

usage: envs/judge/bin/python -I training/judge/new_sources.py [--per-set 250] [--per-repo 2] [--seed 0]
           [--tag trial] [--only scaleswe] [--exclude <ids file> ...]

Reads the raw parquets in data/outside/candidates/ and writes:
  data/outside/candidates/norm/<set>.parquet   every task of the set, in the columns build_packets.py and
                                               export_tasks.py read (instance_id, repo, base_commit, problem_statement,
                                               hints_text, patch, test_patch, FAIL_TO_PASS, PASS_TO_PASS, created_at,
                                               docker_image, install_config) + source, workdir, pre_commands
  data/outside/candidates/trial_<set>.ids      the sample: ids not already in tasks/outside_manifest.csv, repos not
                                               matching the holdout pattern, at most --per-repo tasks per repo

Scale-SWE notes: `repo` is owner/name built from `user` + `repo`; base_commit = parent_commit; FAIL_TO_PASS and
PASS_TO_PASS are JSON strings (PASS_TO_PASS cut to the test files that run); tests come as f2p_patch (a diff) and/or f2p_script (a generated test file the F2P ids
call test_fail_to_pass.py). test_patch = f2p_patch, plus the script as a new-file diff at the repo root when the
F2P ids name it. Scale-SWE has no creation date.
"""
import argparse
import glob
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
C = ROOT / "data/outside/candidates"
# same pattern as training/rl/sampler.py HOLDOUT_LIKE (2026-11-01), matched on the repo name AND the whole id: the sampler
# reads owner__repo-NUM ids, and Scale-SWE ids (user_repo_prNNN) reach it whole
HOLDOUT = r"(?i)fastapi|rich|requests|httpx"


def new_file_diff(path, text):
    lines = text.splitlines()
    body = "\n".join("+" + l for l in lines)
    return f"diff --git a/{path} b/{path}\nnew file mode 100644\n--- /dev/null\n+++ b/{path}\n" \
           f"@@ -0,0 +1,{len(lines)} @@\n{body}\n"


PYTEST = "pytest --no-header -rA --tb=line --color=no -p no:cacheprovider -W ignore::DeprecationWarning"


def files(test_patch):
    return set(re.findall(r"diff --git a/.* b/(.*)", test_patch))


def v2_python():
    d = pd.read_parquet(C / "nebius_SWE-rebench-V2_1.parquet")
    d = d[d.language == "python"].copy()
    d["docker_image"] = d.image_name
    d["hints_text"] = ""
    d["source"] = "swe-rebench-v2"
    d["workdir"] = ""   # the image's WORKDIR (outside.image_info)
    d["pre_commands"] = ""
    d["created_at"] = d.created_at.astype(str)
    return d


def scale_swe():
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(C / "AweAI-Team_Scale-SWE_*.parquet")))])
    d = d.copy()
    d["repo"] = d.user + "/" + d.repo
    d["base_commit"] = d.parent_commit
    d["FAIL_TO_PASS"] = d.FAIL_TO_PASS.map(json.loads)
    d["PASS_TO_PASS"] = d.PASS_TO_PASS.map(json.loads)

    def tp(r):
        out = r.f2p_patch or ""
        script = r.f2p_script or ""
        if script and any("test_fail_to_pass" in t for t in r.FAIL_TO_PASS):
            out = (out.rstrip("\n") + "\n" if out else "") + new_file_diff("test_fail_to_pass.py", script)
        return out
    d["test_patch"] = d.apply(tp, axis=1)
    d["docker_image"] = d.image_url
    d["hints_text"] = ""
    d["created_at"] = ""
    # no test command ships with Scale-SWE: pytest on the test_patch's files (outside.test_command appends them), the
    # same flags as SWE-rebench-V2. PASS_TO_PASS lists the whole suite; keep only tests in the files that run.
    d["install_config"] = [{"test_cmd": PYTEST}] * len(d)
    d["PASS_TO_PASS"] = [[t for t in p2p if t.split("::")[0] in files(tp)] for p2p, tp in zip(d.PASS_TO_PASS, d.test_patch)]
    d["source"] = "scale-swe"
    return d


COLS = ["instance_id", "repo", "base_commit", "problem_statement", "hints_text", "patch", "test_patch",
        "FAIL_TO_PASS", "PASS_TO_PASS", "created_at", "docker_image", "install_config", "source", "workdir",
        "pre_commands"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-set", type=int, default=250)
    ap.add_argument("--per-repo", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="trial", help="ids file prefix: <tag>_<set>.ids")
    ap.add_argument("--only", help="one set (v2py | scaleswe)")
    ap.add_argument("--exclude", action="append", default=[], help="ids file(s) to leave out (e.g. the trial)")
    a = ap.parse_args()
    ours = pd.read_csv(ROOT / "tasks/outside_manifest.csv")
    known = set(ours.id) | {i for f in a.exclude for i in Path(f).read_text().split()}
    (C / "norm").mkdir(exist_ok=True)
    for name, fn in [("v2py", v2_python), ("scaleswe", scale_swe)]:
        if a.only and name != a.only:
            continue
        d = fn()[COLS]
        d.to_parquet(C / "norm" / f"{name}.parquet")
        ok = d[~d.instance_id.isin(known) & ~d.repo.str.split("/").str[-1].str.contains(HOLDOUT) & ~d.instance_id.str.contains(HOLDOUT)
               & (d.FAIL_TO_PASS.map(len) > 0) & (d.test_patch.str.len() > 0)]
        ok = ok.sample(frac=1, random_state=a.seed).groupby("repo").head(a.per_repo)
        pick = ok.head(a.per_set)
        (C / f"{a.tag}_{name}.ids").write_text("\n".join(pick.instance_id) + "\n")
        print(f"{name}: {len(d)} tasks, {len(ok)} eligible after filters + per-repo cap, sampled {len(pick)} "
              f"from {pick.repo.nunique()} repos")


if __name__ == "__main__":
    main()
