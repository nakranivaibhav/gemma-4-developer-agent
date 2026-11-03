"""Build the Kaggle Task Difficulty Map page from task_features.json + Opus labels (2026-11-02).
usage: .venv/bin/python -I analysis/task_map_build.py "$PWD" <task_features.json> <out.html>
Writes results/task_map/task_rows.json and the page. Labels: results/task_map/labels.jsonl.
Clock tiers use runs on the ORIGINAL issue text only (what Kaggle shows); repaired-text runs are a separate column."""
import collections, json, os, statistics as st, subprocess, sys
os.chdir(sys.argv[1])
T = json.load(open(sys.argv[2]))
L = {json.loads(l)["id"]: json.loads(l) for l in open("results/task_map/labels.jsonl")}
assert set(L) == set(T)

def rate(h, keys):
    r = sum(h[k]["runs"] for k in keys if k in h); s = sum(h[k]["solved"] for k in keys if k in h)
    return (s / r if r else None), s, r

rows = []
for i, t in sorted(T.items()):
    h = t["history"]; lab = L[i]
    r31, s31, n31 = rate(h, ["31B"]); re2, se2, ne2 = rate(h, ["E2B", "E2B+A"]); re4, _, _ = rate(h, ["E4B", "E4B+A"])
    small = sum(h[k]["solved_in_clock"] for k in ("E2B", "E2B+A", "E4B", "E4B+A") if k in h)
    if t["split"] == "excluded": tier = "unscoreable"
    elif t["any_solved"] == 0: tier = "never_solved"
    elif t["any_solved_in_clock"] == 0: tier = "over_budget_only"
    elif small == 0: tier = "big_model_only"
    else: tier = "small_model_can"
    mins = [v["min_solve_s"] for k, v in h.items() if k != "Qwen27B" and v.get("min_solve_s")]
    rep = t.get("repaired_text") or {}
    rows.append(dict(id=i, repo=t["repo"], split={"tune": "train", "holdout": "holdout", "excluded": "unscoreable"}[t["split"]], tier=tier,
        created=t["created"], title=t["title"][:110], cat=lab["category"], summary=lab["summary"], area=lab["area"], kind=lab["issue_kind"],
        loc=lab["location_given"], spec=lab["fix_spec"], newapi=lab["needs_new_api"], stated=lab["names_stated"], scope=lab["fix_scope"],
        dom=lab["domain_knowledge"], hard=lab["hard_reason"], diff=lab["difficulty"], add=t["fix"]["tok_added"], rem=t["fix"]["tok_removed"],
        files=t["fix"]["files"], hunks=t["fix"]["hunks"], newdefs=t["fix"]["new_defs"], tests=t["tests_added"], itok=t["issue_tokens"],
        r31=None if r31 is None else round(r31, 3), n31=n31, s31=s31, re2=None if re2 is None else round(re2, 4), ne2=ne2, se2=se2,
        re4=None if re4 is None else round(re4, 3), minS=min(mins) if mins else None, runs=t["runs_total"], excl=t["excluded_reason"][:140],
        rep_runs=rep.get("runs", 0), rep_solved=rep.get("solved", 0)))
json.dump(rows, open("results/task_map/task_rows.json", "w"), separators=(",", ":"))

U = [r for r in rows if r["split"] != "unscoreable"]
m = lambda xs, k: st.mean([x[k] for x in xs if x[k] is not None])
P = lambda a, b: f"{round(100 * a / b)}%"
pc = lambda v: (f"{100 * v:.1f}".rstrip("0").rstrip(".") + "%") if v < 0.1 else f"{round(100 * v)}%"
T_ = lambda k: [r for r in U if r["cat"] == k]
inclock = lambda xs: sum(r["tier"] in ("small_model_can", "big_model_only") for r in xs)
never = lambda xs: sum(r["tier"] == "never_solved" for r in xs)
bug, feat, enh = T_("bug_fix"), T_("feature"), T_("enhancement")
rare = [r for r in U if r["cat"] not in ("bug_fix", "feature", "enhancement")]
ho = [r for r in U if r["split"] == "holdout"]; tr = [r for r in U if r["split"] == "train"]
nonbug = [r for r in U if r["cat"] != "bug_fix"]
bspec = {k: [r for r in bug if r["spec"] == k] for k in ("exact", "clear", "vague")}
brepo = {k: [r for r in bug if r["repo"] == k] for k in ("requests", "fastapi", "rich")}
cnt = collections.Counter(r["cat"] for r in U)
LBL = {"bug_fix": "bug fixes", "enhancement": "behaviour changes", "feature": "new features", "deprecation_removal": "deprecations",
       "docs": "docs fixes", "perf": "performance changes", "refactor": "refactors", "tooling_ci": "tooling task", "compat_deps": "compatibility"}
F = [
    f"<b>Two thirds of the scoreable tasks are bug fixes</b> ({len(bug)} of {len(U)}). The rest: " + ", ".join(f"{n} {LBL[k]}" for k, n in cnt.most_common() if k != "bug_fix") + ".",
    f"<b>The two splits differ by type.</b> The holdout is {sum(r['cat']=='bug_fix' for r in ho)} bug fixes out of {len(ho)}, all rich. Training holds {sum(r['split']=='train' for r in nonbug)} of the {len(nonbug)} tasks of other types, mostly fastapi.",
    f"<b>Bug fixes are the solvable core.</b> The 31B solves {pc(m(bug,'r31'))} of runs and E2B {pc(m(bug,'re2'))}. {inclock(bug)} of {len(bug)} have been solved inside the clock. A typical bug fix adds {round(st.median(r['add'] for r in bug))} tokens in 1 file.",
    f"<b>New features are the hardest common type.</b> The 31B solves {pc(m(feat,'r31'))}, and {never(feat)} of {len(feat)} were never solved. A typical feature adds {round(st.median(r['add'] for r in feat))} tokens across {st.median(r['files'] for r in feat):g} files, and {sum(r['scope'] in ('multi_place','large') for r in feat)} of {len(feat)} touch several places or are large.",
    f"<b>Behaviour changes look easy but small models miss them.</b> {sum(r['spec']!='vague' for r in enh)} of {len(enh)} have a clear issue, and the median fix adds only {round(st.median(r['add'] for r in enh))} tokens. Yet E2B solves {pc(m(enh,'re2'))} (31B {pc(m(enh,'r31'))}). The labels point to why: the tests often check an exact error message, string format or schema shape.",
    f"<b>The rare types are mostly out of reach.</b> Across {len(rare)} deprecation, docs, performance, refactor and tooling tasks, {never(rare)} were never solved and the 31B averages {pc(m(rare,'r31'))}. Their fixes are larger: median {round(st.median(r['add'] for r in rare))} tokens.",
    f"<b>Within bug fixes, issue clarity decides most of it.</b> Exact issues: 31B {pc(m(bspec['exact'],'r31'))}, E2B {pc(m(bspec['exact'],'re2'))}. Clear: {pc(m(bspec['clear'],'r31'))} and {pc(m(bspec['clear'],'re2'))}. Vague: {pc(m(bspec['vague'],'r31'))} and {pc(m(bspec['vague'],'re2'))}. By repo, requests bug fixes are easiest ({pc(m(brepo['requests'],'r31'))}), then fastapi ({pc(m(brepo['fastapi'],'r31'))}), then rich ({pc(m(brepo['rich'],'r31'))}).",
]
# ---- test_v2 next to the Kaggle public tasks (results/task_map/test_rows.json from analysis/test_set_features.py + labels)
TEST = json.load(open("results/task_map/test_rows.json"))
TO = [t for t in TEST if t["source"] == "outside_heldout"]; TK = [t for t in TEST if t["source"] == "kaggle_holdout"]
sh = lambda xs, f: sum(1 for x in xs if f(x)) / len(xs)
rare_t = lambda x: x["cat"] not in ("bug_fix", "feature", "enhancement")
TF = [
    f"<b>Our test set is more bug-fix heavy than the Kaggle public tasks:</b> {pc(sh(TEST, lambda x: x['cat']=='bug_fix'))} vs {pc(sh(U, lambda x: x['cat']=='bug_fix'))}. Behaviour changes are {pc(sh(TEST, lambda x: x['cat']=='enhancement'))} vs {pc(sh(U, lambda x: x['cat']=='enhancement'))}, new features {pc(sh(TEST, lambda x: x['cat']=='feature'))} vs {pc(sh(U, lambda x: x['cat']=='feature'))}, and the rare types (deprecation, docs, refactor, tooling, performance) {pc(sh(TEST, rare_t))} vs {pc(sh(U, rare_t))}.",
    f"<b>The issue text has a different form.</b> {pc(sh(TO, lambda x: x['kind']=='bug_report'))} of the outside test tasks are user bug reports, a form the Kaggle public tasks don't have at all: they are PR descriptions ({pc(sh(U, lambda x: x['kind']=='pr_description'))}) or one-line titles ({pc(sh(U, lambda x: x['kind']=='minimal'))}). Bug reports are longer: the median test issue is {round(st.median(x['itok'] for x in TEST))} tokens vs {round(st.median(x['itok'] for x in U))}.",
    f"<b>Test fixes are a little smaller in the tail.</b> Medians are close ({round(st.median(x['add'] for x in TEST))} vs {round(st.median(x['add'] for x in U))} tokens), but large changes are {pc(sh(TEST, lambda x: x['scope']=='large'))} of the test vs {pc(sh(U, lambda x: x['scope']=='large'))} of the public tasks. Several-place fixes are similar ({pc(sh(TEST, lambda x: x['scope']=='multi_place'))} vs {pc(sh(U, lambda x: x['scope']=='multi_place'))}).",
    f"<b>Test issues are clearer.</b> {pc(sh(TEST, lambda x: x['spec']=='vague'))} are vague vs {pc(sh(U, lambda x: x['spec']=='vague'))}, mostly because the outside issues are full bug reports ({pc(sh(TO, lambda x: x['spec']=='vague'))} vague). Outside-knowledge needs and labelled difficulty are about the same (mean {st.mean(x['diff'] for x in TEST):.1f} vs {st.mean(x['diff'] for x in U):.1f}).",
    f"<b>Repos:</b> the public tasks come from 4 repos. The test set spans {len(set(x['repo'] for x in TEST))}, led by sympy ({sum(x['repo']=='sympy' for x in TEST)}), rich ({sum(x['repo']=='rich' for x in TEST)}), astropy ({sum(x['repo']=='astropy' for x in TEST)}) and litellm ({sum(x['repo']=='litellm' for x in TEST)}). The hidden test uses private repos the public set doesn't include, so wider repo coverage is closer to it.",
]
html = open("analysis/task_map_template.html").read()
date = subprocess.check_output(["date", "-u", "+%Y-%m-%d"]).decode().strip()
html = (html.replace("__DATA__", json.dumps(rows, separators=(",", ":"))).replace("__FINDINGS__", json.dumps("".join(f"<li>{f}</li>" for f in F)))
        .replace("__TEST__", json.dumps(TEST, separators=(",", ":"))).replace("__TESTFINDINGS__", json.dumps("".join(f"<li>{f}</li>" for f in TF)))
        .replace("__RUNS__", f"{sum(r['runs'] for r in rows):,}").replace("__DATE__", date))
open(sys.argv[3], "w").write(html)
print("\n".join(F)); print(collections.Counter(r["tier"] for r in U))
