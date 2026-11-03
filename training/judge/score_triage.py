"""Score a triage run against reference labels (2026-11-02).

usage: python3 training/judge/score_triage.py --run triage_cal_r1 [--ref results/task_map/labels.jsonl ...]
           [--ids-file F] [--disagree OUT.jsonl] [--vs-run OTHER_RUN]

Reference labels: results/task_map/labels.jsonl (129 Kaggle) and results/task_map/test_outside_labels.jsonl (90
outside test), both from 2026-11-02 Opus labelling of truncated text dumps (no boundary rules), so a disagreement is
a question, not an error. Also compares fastapi tasks with the PR title's gitmoji, and with --vs-run, a second triage
run (stability). Prints category agreement, the confusion table, and agreement on the other fields; writes the
category disagreements to --disagree for adjudication.
"""
import argparse
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REFS = [ROOT / "results/task_map/labels.jsonl", ROOT / "results/task_map/test_outside_labels.jsonl"]
FIELDS = ["issue_kind", "location_given", "fix_spec", "needs_new_api", "names_stated", "fix_scope",
          "domain_knowledge"]
GITMOJI = {"✨": "feature", "🐛": "bug_fix", "♻️": "refactor", "📝": "docs", "⚡️": "perf", "⚡": "perf",
           "🔥": "deprecation_removal", "🗑️": "deprecation_removal", "👷": "tooling_ci", "⬆️": "compat_deps",
           "🔧": "tooling_ci", "🚸": "enhancement", "🥅": "enhancement", "💥": "enhancement"}


def norm(v):
    if isinstance(v, bool):
        return "yes" if v else "no"
    return str(v)


def load_run(run):
    out = {}
    for f in (ROOT / "runs/judge" / run).glob("*.json"):
        if f.name == "run.json":
            continue
        o = json.loads(f.read_text())
        if o.get("label"):
            out[o["id"]] = o["label"]
    return out


def gitmoji(title):
    for k, v in GITMOJI.items():
        if title.startswith(k):
            return v
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ref", action="append")
    ap.add_argument("--ids-file")
    ap.add_argument("--disagree")
    ap.add_argument("--vs-run")
    a = ap.parse_args()
    lab = load_run(a.run)
    ref = {}
    for p in (a.ref or REFS):
        for l in open(p):
            r = json.loads(l)
            ref[r["id"]] = r
    ids = [i for i in (Path(a.ids_file).read_text().split() if a.ids_file else sorted(lab)) if i in lab and i in ref]
    print(f"{a.run}: {len(lab)} labels, {len(ids)} with a reference label")
    agree = sum(lab[i]["category"] == ref[i]["category"] for i in ids)
    second = sum(lab[i]["category"] != ref[i]["category"] and lab[i]["secondary_category"] == ref[i]["category"]
                 for i in ids)
    print(f"category agreement {agree}/{len(ids)} = {agree / max(1, len(ids)):.0%}; of the rest, the reference is "
          f"the triage's runner-up in {second}")
    bug = sum((lab[i]["category"] == "bug_fix") == (ref[i]["category"] == "bug_fix") for i in ids)
    print(f"bug_fix vs not agreement {bug}/{len(ids)} = {bug / max(1, len(ids)):.0%}")
    conf = collections.Counter((ref[i]["category"], lab[i]["category"]) for i in ids)
    cats = sorted({c for p in conf for c in p})
    w = max(len(c) for c in cats)
    print("\nconfusion (rows = reference, columns = triage):")
    print(" " * (w + 1) + " ".join(c[:6].rjust(6) for c in cats))
    for r in cats:
        print(r.ljust(w + 1) + " ".join(str(conf.get((r, c), "") or ".").rjust(6) for c in cats))
    print("\nby confidence:", {k: f"{sum(lab[i]['category'] == ref[i]['category'] for i in ids if lab[i]['confidence'] == k)}"
                                  f"/{sum(lab[i]['confidence'] == k for i in ids)}" for k in ("high", "medium", "low")})
    print("other:", [(i, lab[i]["other_category"]) for i in ids if lab[i]["category"] == "other"])
    print("host_exclusion:", collections.Counter(lab[i]["host_exclusion"] for i in ids))
    print("\nother fields (exact agreement):")
    for k in FIELDS:
        n = sum(norm(lab[i][k]) == norm(ref[i].get(k)) for i in ids)
        print(f"  {k:17s} {n}/{len(ids)} = {n / max(1, len(ids)):.0%}")
    d1 = sum(abs(int(lab[i]["difficulty"]) - int(ref[i]["difficulty"])) <= 1 for i in ids)
    print(f"  difficulty ±1     {d1}/{len(ids)} = {d1 / max(1, len(ids)):.0%}")
    rows = {json.loads(l)["instance_id"]: json.loads(l) for l in open(ROOT / "data/tasks.jsonl")}
    gm = [(i, gitmoji(rows[i]["problem_statement"])) for i in ids if i in rows]
    gm = [(i, g) for i, g in gm if g]
    if gm:
        print(f"\ngitmoji (fastapi titles, {len(gm)} tasks): triage agrees {sum(lab[i]['category'] == g for i, g in gm)}, "
              f"reference agrees {sum(ref[i]['category'] == g for i, g in gm)}")
        print("  by emoji class:", dict(collections.Counter((g, lab[i]["category"]) for i, g in gm)))
    if a.vs_run:
        other = load_run(a.vs_run)
        both = [i for i in ids if i in other]
        s = sum(lab[i]["category"] == other[i]["category"] for i in both)
        print(f"\nstability vs {a.vs_run}: {s}/{len(both)} same category")
    if a.disagree:
        with open(a.disagree, "w") as f:
            for i in ids:
                if lab[i]["category"] != ref[i]["category"]:
                    f.write(json.dumps({"id": i, "triage": lab[i]["category"], "triage_2nd": lab[i]["secondary_category"],
                                        "triage_conf": lab[i]["confidence"], "triage_reason": lab[i]["category_reason"],
                                        "ref": ref[i]["category"], "ref_summary": ref[i]["summary"]}) + "\n")
        print(f"\nwrote {sum(lab[i]['category'] != ref[i]['category'] for i in ids)} disagreements to {a.disagree}")


if __name__ == "__main__":
    main()
