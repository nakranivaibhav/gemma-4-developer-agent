"""What the RL pipeline actually trains on, by triage label (2026-11-02): the kept train pool, E2B's pass-1 solve rate
per label, the RL pool (pass-1 solved + screen-promoted), the screen's promotion rate, all next to the Kaggle mix.

usage: python3 analysis/train_pool_mix.py

Inputs: results/train_triage/labels.tsv (train_filter.py), runs/judge/triage_train/<id>.json (full labels),
runs/judge/triage_v2_cal/<id>.json (the Kaggle tasks, same agent and prompt), tasks/manifest.csv (Kaggle splits),
results/outside_task_runs.jsonl (pass1_* = E2B base, one try per task; screenrl* = E2B, 4 tries), RL pool
training/rl/pools/outside_e2b_pass1.txt + data/outside/screen_rl_promoted.ids. "Solved" = resolved_kaggle (inside the
Kaggle clock), the RL reward's own test.
"""
import collections
import csv
import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIZES = ["<=50", "51-200", "201-1k", "1k-2k", ">2k"]
CATS = ["bug_fix", "feature", "enhancement", "deprecation_removal", "perf", "compat_deps", "refactor"]


def ids(p):
    return {l.strip() for l in open(ROOT / p) if l.strip() and not l.startswith("#")}


def labels(run):
    out = {}
    for f in glob.glob(str(ROOT / f"runs/judge/{run}/*.json")):
        if not f.endswith("run.json"):
            o = json.load(open(f))
            if o.get("label"):
                out[o["id"]] = o["label"]
    return out


def size_bin(t):
    return "<=50" if t <= 50 else "51-200" if t <= 200 else "201-1k" if t <= 1000 else "1k-2k" if t <= 2000 else ">2k"


def mix(items, key, order=None):
    c = collections.Counter(key(x) for x in items)
    n = sum(c.values()) or 1
    keys = order or [k for k, _ in c.most_common()]
    return {k: c[k] / n for k in keys}, n


def main():
    rows = {r["id"]: r for r in csv.DictReader(open(ROOT / "results/train_triage/labels.tsv"), delimiter="\t")}
    keep = [i for i, r in rows.items() if r["keep"] == "yes"]
    L = labels("triage_train")
    # Kaggle: scoreable public tasks minus the kinds the host leaves out (as in test_v3_select)
    man = list(csv.DictReader(open(ROOT / "tasks/manifest.csv")))
    kl = labels("triage_v2_cal")
    kag = [r["id"] for r in man if r["split"] != "excluded" and r["id"] in kl
           and kl[r["id"]]["category"] not in ("docs", "tooling_ci")]
    ksize = {}
    for p in glob.glob("/home/vaibhav/data/gemma4/judge/triage_packets/*/size.json"):
        ksize[Path(p).parent.name] = json.load(open(p))["fix"]["tok_added"]
    p1, sc = collections.defaultdict(list), collections.defaultdict(list)
    for l in open(ROOT / "results/outside_task_runs.jsonl"):
        r = json.loads(l)
        if r["run_id"].startswith("pass1"):
            p1[r["id"]].append(bool(r.get("resolved_kaggle")))
        elif r["run_id"].startswith("screenrl"):
            sc[r["id"]].append(bool(r.get("resolved_kaggle")))
    pool, prom = ids("training/rl/pools/outside_e2b_pass1.txt"), ids("data/outside/screen_rl_promoted.ids")
    rl = pool | prom
    ks = set(keep)
    print(f"kept pool {len(keep)}; pass-1 tried {sum(i in p1 for i in keep)}; RL pool {len(rl)} "
          f"(pass-1 {len(pool)} + promoted {len(prom)}), of which in the kept pool {len(rl & ks)}, "
          f"dropped by the filter {sorted(i for i in rl if i in rows and rows[i]['keep'] == 'no')}, "
          f"not in the usable pool {len([i for i in rl if i not in rows])}")
    rlk = sorted(rl & ks)

    def table(title, kfun, tfun, order):
        km, kn = mix(kag, kfun, order)
        pm, pn = mix(keep, tfun, order)
        rm, rn = mix(rlk, tfun, order)
        print(f"\n{title:22s} {'Kaggle':>8s} {'kept pool':>10s} {'E2B pass-1 solve':>17s} {'RL pool':>8s}   (n {kn} / {pn} / {rn})")
        for k in order:
            tried = [i for i in keep if tfun(i) == k and i in p1]
            sr = sum(any(p1[i]) for i in tried) / len(tried) if tried else float("nan")
            print(f"  {k:20s} {km[k]:8.1%} {pm[k]:10.1%} {sr:12.1%} (n={len(tried):4d}) {rm[k]:8.1%}")

    table("type", lambda i: kl[i]["category"], lambda i: L[i]["category"], CATS)
    table("fix size (tokens)", lambda i: size_bin(ksize[i]), lambda i: rows[i]["size_bin"], SIZES)
    table("difficulty (triage)", lambda i: kl[i]["difficulty"], lambda i: L[i]["difficulty"], list("12345"))
    table("issue text form", lambda i: kl[i]["issue_kind"], lambda i: L[i]["issue_kind"],
          ["pr_description", "bug_report", "minimal"])
    table("fix scope", lambda i: kl[i]["fix_scope"], lambda i: L[i]["fix_scope"],
          sorted({L[i]["fix_scope"] for i in keep} | {kl[i]["fix_scope"] for i in kag}))
    table("names stated", lambda i: kl[i]["names_stated"], lambda i: L[i]["names_stated"],
          sorted({L[i]["names_stated"] for i in keep} | {kl[i]["names_stated"] for i in kag}))
    # the screen: 4 E2B tries on tasks pass 1 did not solve; promoted = solved on some but not all tries
    scr = [i for i in sc if i in ks and len(sc[i]) >= 4]
    print(f"\nscreen: {len(scr)} kept tasks with >= 4 tries; solved k of 4:",
          dict(sorted(collections.Counter(sum(sc[i]) for i in scr).items())))
    for name, f, order in [("difficulty", lambda i: L[i]["difficulty"], list("12345")),
                           ("fix size", lambda i: rows[i]["size_bin"], SIZES),
                           ("type", lambda i: L[i]["category"], CATS[:3])]:
        out = []
        for k in order:
            g = [i for i in scr if f(i) == k]
            if g:
                out.append(f"{k}: {sum(0 < sum(sc[i]) for i in g)}/{len(g)}")
        print(f"  any-solve rate by {name}: " + ", ".join(out))
    deck = [l.strip() for l in open(ROOT / "data/outside/screen_rl_deck.ids") if l.strip()]
    left = [i for i in deck if i not in sc]
    print(f"\ndeck {len(deck)}, not yet screened {len(left)}, of which in the kept pool {sum(i in ks for i in left)}; "
          f"by difficulty", dict(sorted(collections.Counter(L[i]["difficulty"] for i in left if i in ks).items())))
    rc = collections.Counter(rows[i]["repo"] for i in keep)
    top = rc.most_common(10)
    print(f"\nrepos in kept pool {len(rc)}; top 10 hold {sum(v for _, v in top) / len(keep):.1%}:", top[:10])
    rr = collections.Counter(rows[i]["repo"] for i in rlk)
    print(f"repos in RL pool {len(rr)}; top 5:", rr.most_common(5))


if __name__ == "__main__":
    main()
