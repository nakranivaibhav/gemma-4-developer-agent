"""Failure analysis of RL training tries: where unsolved tries fail and how the agent behaved (docs/trace_analysis_15_nov.md).

usage (repo root):
  python -I analysis/trace_failures.py extract runs/rl/e4b_m2_box/run/tries rows.jsonl     # one row per scored try
  python -I analysis/trace_failures.py extract_eval runs/rl/test_v4_<exp>_s0010/ledger.jsonl rows.jsonl <task jsonl>...
  python -I analysis/trace_failures.py report rows.jsonl labels.json                        # outcome tables
  python -I analysis/trace_failures.py compare rows.jsonl [long1.jsonl test_s0010.jsonl ...] # drift + winners vs losers
A try is scored by training/rl/reward.classify(row, "at_cut"); excluded tries are left out. "Right file" = the patch
touches a non-test, non-doc file that the task's reference patch touches. labels.json: task id -> set name.
"""
import collections as C
import glob
import json
import multiprocessing as mp
import os
import re
import statistics as st
import sys

sys.path.insert(0, ".")
from training.rl import reward  # noqa: E402

TESTY = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|conftest\.py$")
DOCY = re.compile(r"\.(md|rst|txt|cfg|toml|ini|yml|yaml|json|lock)$|(^|/)(docs?|changelog|CHANGES|HISTORY|AUTHORS)", re.I)

def files(diff):
    """Files a patch touches: `diff --git` headers, or `--- a/` / `+++ b/` lines (Kaggle task patches have only those)."""
    d = diff or ""
    return set(re.findall(r"^diff --git a/(\S+) b/", d, re.M)) | set(re.findall(r"^(?:---|\+\+\+) [ab]/(\S+)", d, re.M))

def src(fs):
    return {f for f in fs if not TESTY.search(f) and not DOCY.search(f)}

def obs_status(o):
    c = o.get("content") if isinstance(o, dict) else None
    try:
        j = json.loads(c) if isinstance(c, str) else (c or {})
    except Exception:
        return "?", ""
    if not isinstance(j, dict):
        return "?", ""
    return j.get("status", "?"), (j.get("error_type") or "") + ":" + (j.get("error_message") or "")[:90]

def features(r, task, trace_file, patch_file, step, where):
    """One scored try -> its row; None when reward.classify excludes it."""
    o = reward.classify(r, "at_cut")
    if o.reward is None:
        return None
    gold = src(files(task.get("patch")))
    pdiff = open(patch_file).read() if patch_file and os.path.exists(patch_file) else ""
    mine_all = files(pdiff); mine = src(mine_all)
    calls = []
    if trace_file and os.path.exists(trace_file):
        for s in json.load(open(trace_file))["steps"]:
            for c in s.get("tool_calls") or []:
                stt, err = obs_status(s.get("observation") or {})
                a = c.get("arguments") or {}
                calls.append((c.get("function_name"), (a.get("command") or a.get("filepath") or "")[:200], stt, err))
    first_edit = next((i + 1 for i, c in enumerate(calls) if c[0] in ("edit_file", "write_file", "create_file") and c[2] == "ok"), None)
    cmds = [c[1] for c in calls if c[0] == "run_command"]
    ts = r.get("trace_stats") or {}
    out = r.get("outside") or {}
    f2p = (out.get("f2p_pass"), out.get("f2p_total"))
    if f2p[1] is None:  # Kaggle rows: the hidden test file's own counts
        n = sum(r.get(k) or 0 for k in ("tests_passed", "tests_failed", "tests_errors"))
        f2p = (r.get("tests_passed") or 0, n or None)
    return dict(
        step=step, id=r["id"], reward=o.reward, kind=o.kind,
        cut=bool(r.get("kaggle_cut")), kaggle_s=r.get("kaggle_s"), cut_at=r.get("kaggle_cut_at_tool_calls"),
        ncalls=len(calls), first_edit=first_edit, patch_chars=r.get("patch_chars") or 0,
        gold=sorted(gold), gold_n=len(gold), gold_lines=sum(1 for l in (task.get("patch") or "").splitlines() if l[:1] in "+-" and l[:3] not in ("+++", "---")),
        mine=sorted(mine), mine_tests=sorted(f for f in mine_all if TESTY.search(f)), mine_other=sorted(mine_all - mine - {f for f in mine_all if TESTY.search(f)}),
        hit_any=bool(gold & mine), hit_all=bool(gold) and gold <= mine,
        f2p=f2p, p2p=(out.get("p2p_pass"), out.get("p2p_total")),
        stripped=out.get("patch_stripped"), harness_error=(r.get("harness_error") or "")[:160], agent_error=(out.get("agent_error") or "")[:100],
        ran_tests=sum(bool(re.search(r"pytest|unittest|tox|nox|python -m test|manage\.py test", c)) for c in cmds),
        ran_pyc=sum("python -c" in c or "python3 -c" in c for c in cmds),
        by_tool=ts.get("by_tool"), tool_errors=ts.get("tool_errors"), malformed=ts.get("malformed_calls"), repeated=ts.get("repeated_calls"),
        edit_failed_only=ts.get("files_edit_failed_only"), ended=ts.get("ended_with"), submit=ts.get("submit_patch_calls"),
        out_tok=r.get("kaggle_out_tokens"), think=ts.get("thinking_chars"), max_prompt=ts.get("max_prompt_tokens"),
        errs=[c[3] for c in calls if c[2] not in ("ok",)][:40], tools=[c[0] for c in calls],
        problem_len=len(task.get("problem_statement") or ""), text_form=task.get("text_form"),
        kaggle=not out, run_id=r.get("run_id"), dir=where)


def one(d):
    """A training try folder (runs/rl/<exp>/tries/step_NNNN/<try>/)."""
    try:
        r = json.loads(open(os.path.join(d, "ledger.jsonl")).readline())
        task = json.loads(open(os.path.join(d, "task.jsonl")).readline())
        pf = glob.glob(os.path.join(d, "patches", "*.diff")); tf = glob.glob(os.path.join(d, "traces", "*.json"))
        return features(r, task, tf[0] if tf else None, pf[0] if pf else None, int(d.split("step_")[1][:4]), d)
    except Exception as e:
        return {"bad": d, "err": repr(e)[:200]}


def one_eval(job):
    """A row of a test check's ledger (runs/rl/test_v4_<exp>_sNNNN/ledger.jsonl); paths in it are relative to the repo."""
    r, task, step, where = job
    try:
        return features(r, task, r.get("trace"), r.get("patch"), step, where)
    except Exception as e:
        return {"bad": where, "err": repr(e)[:200]}


def extract(root, out_path):
    dirs = [d.rstrip("/") for d in sorted(glob.glob(f"{root}/step_*/*/")) if os.path.exists(d + "ledger.jsonl")]
    with mp.Pool(16) as p:
        rows = [x for x in p.map(one, dirs, chunksize=20) if x]
    with open(out_path, "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    print(len(dirs), "tries", len(rows), "scored rows", sum("bad" in x for x in rows), "unreadable")


def report(rows_path, labels_path):
    rows = [json.loads(l) for l in open(rows_path)]
    rows = [r for r in rows if "bad" not in r]
    lab = json.load(open(labels_path))
    for r in rows: r["set"] = lab.get(r["id"], "?")
    def pct(a, b): return f"{a/b:5.1%}" if b else "  -  "
    def bucket(r):
        if r["reward"] == 1: return "0 solved"
        fp, ft = r["f2p"]; pp, pt = r["p2p"]
        if not r["patch_chars"]: return "1 no edit on disk"
        if r["gold_n"] and not r["hit_any"]: return "2 edited only wrong files"
        if ft and fp == 0: return "3 right file, 0 target tests pass"
        if ft and fp < ft: return "4 right file, some target tests pass"
        if ft and fp == ft and pt and pp < pt: return "5 targets pass, broke old tests"
        return "6 other (tests pass, judged fail)"
    n = len(rows)
    print(f"tries {n}, solved {pct(sum(r['reward'] for r in rows), n)}, hit the 330 s clock {pct(sum(r['cut'] for r in rows), n)}")
    print("\n== where unsolved tries fail (share of ALL tries), by set ==")
    sets = ["all", "block1", "similar", "hard"]
    tab = {s: C.Counter() for s in sets}
    for r in rows:
        for s in ("all", r["set"]):
            if s in tab: tab[s][bucket(r)] += 1; tab[s]["n"] += 1
    ks = sorted({k for t in tab.values() for k in t if k != "n"})
    print(f"{'':40}" + "".join(f"{s:>9}" for s in sets))
    for k in ks: print(f"{k:40}" + "".join(f"{pct(tab[s][k], tab[s]['n']):>9}" for s in sets))
    print(f"{'tries':40}" + "".join(f"{tab[s]['n']:>9}" for s in sets))
    print("\n== same, split by clock cut (unsolved only) ==")
    for cut in (True, False):
        sub = [r for r in rows if r["reward"] == 0 and r["cut"] == cut]
        c = C.Counter(bucket(r) for r in sub)
        print(f"cut={cut}: {len(sub)} -> " + ", ".join(f"{k[2:]} {pct(v, len(sub))}" for k, v in sorted(c.items())))
    print("\n== early vs late (steps 1-8 vs 18-25) ==")
    for lo, hi in ((1, 8), (9, 17), (18, 25)):
        sub = [r for r in rows if lo <= r["step"] <= hi]; m = len(sub)
        c = C.Counter(bucket(r) for r in sub)
        print(f"steps {lo:>2}-{hi:<2} n={m:5} " + " ".join(f"{k[:1]}:{pct(v, m)}" for k, v in sorted(c.items())),
              f"| cut {pct(sum(r['cut'] for r in sub), m)} calls {st.mean(r['ncalls'] for r in sub):.0f} first_edit {st.median([r['first_edit'] for r in sub if r['first_edit']] or [0])}")
    print("\n== behaviour, solved vs unsolved ==")
    def summ(sub, name):
        m = len(sub)
        fe = [r["first_edit"] for r in sub if r["first_edit"]]
        print(f"{name:10} n={m:5} calls {st.median([r['ncalls'] for r in sub]):4.0f}  first edit at call {st.median(fe) if fe else 0:4.0f}  never edited {pct(sum(not r['first_edit'] for r in sub), m)}"
              f"  ran a test {pct(sum(r['ran_tests']>0 for r in sub), m)}  python -c {pct(sum(r['ran_pyc']>0 for r in sub), m)}"
              f"  tool errors/try {st.mean(r['tool_errors'] or 0 for r in sub):.1f}  repeated/try {st.mean(r['repeated'] or 0 for r in sub):.1f}"
              f"  malformed/try {st.mean(r['malformed'] or 0 for r in sub):.2f}  out tok {st.median([r['out_tok'] or 0 for r in sub]):.0f}  kaggle_s {st.median([r['kaggle_s'] or 0 for r in sub]):.0f}")
    summ([r for r in rows if r["reward"] == 1], "solved")
    summ([r for r in rows if r["reward"] == 0], "unsolved")
    summ([r for r in rows if r["reward"] == 0 and r["cut"]], " unsol+cut")
    summ([r for r in rows if r["reward"] == 0 and not r["cut"]], " unsol+end")
    print("\n== tool mix (mean calls per try) ==")
    for name, sub in (("solved", [r for r in rows if r["reward"] == 1]), ("unsolved", [r for r in rows if r["reward"] == 0])):
        c = C.Counter()
        for r in sub:
            for t in r["tools"]: c[t] += 1
        print(name, {k: round(v / len(sub), 1) for k, v in c.most_common(8)})
    print("\n== tool error types (top) ==")
    c = C.Counter()
    for r in rows:
        for e in r["errs"]: c[e.split(":")[0] + ":" + " ".join(e.split(":", 1)[1].split()[:6])] += 1
    for k, v in c.most_common(14): print(f"{v:6} {k[:120]}")
    print("\n== reference fix size vs solve rate ==")
    for name, f in (("1 src file", lambda r: r["gold_n"] == 1), ("2 files", lambda r: r["gold_n"] == 2), ("3+ files", lambda r: r["gold_n"] >= 3), ("0 src files", lambda r: r["gold_n"] == 0)):
        sub = [r for r in rows if f(r)]
        print(f"{name:12} n={len(sub):5} solved {pct(sum(r['reward'] for r in sub), len(sub))} hit-any {pct(sum(r['hit_any'] for r in sub), len(sub))} hit-all {pct(sum(r['hit_all'] for r in sub), len(sub))}")
    for lo, hi in ((0, 10), (11, 30), (31, 80), (81, 200), (201, 10**6)):
        sub = [r for r in rows if lo <= r["gold_lines"] <= hi]
        print(f"gold lines {lo:>3}-{hi:<7} n={len(sub):5} solved {pct(sum(r['reward'] for r in sub), len(sub))} cut {pct(sum(r['cut'] for r in sub), len(sub))}")
    print("\n== edited test or stray files ==")
    print("touched test files", pct(sum(bool(r["mine_tests"]) for r in rows), n), " stray non-src files", pct(sum(bool(r["mine_other"]) for r in rows), n), " patch stripped", pct(sum(bool(r["stripped"]) for r in rows), n))
    print("\n== ended_with ==", C.Counter(r["ended"] for r in rows).most_common(6))
    print("== task text form ==", {k: (v, pct(sum(r['reward'] for r in rows if r['text_form']==k), v)) for k, v in C.Counter(r['text_form'] for r in rows).items()})
    PATS = [
     ("syntax/indent error in patch", r"SyntaxError|IndentationError|TabError"),
     ("import fails (name/module missing)", r"ImportError|ModuleNotFoundError|cannot import name"),
     ("missing attribute/function (API shape)", r"AttributeError"),
     ("wrong signature (TypeError)", r"TypeError"),
     ("NameError", r"NameError"),
     ("assertion (wrong behaviour)", r"AssertionError|assert "),
     ("expected exception not raised", r"DID NOT RAISE|Failed: DID NOT"),
     ("other exception", r"Error|Exception"),
    ]
    def classify(log):
        # failing lines of pytest -rA summary + --tb=line lines
        fl = [l for l in log.splitlines() if re.match(r"(FAILED|ERROR) ", l) or re.search(r"\.py:\d+: \w*(Error|Exception)", l)]
        text = "\n".join(fl) if fl else log[-4000:]
        for name, p in PATS:
            if re.search(p, text): return name
        return "no failure line (tests missing/not run)"
    tab = C.Counter(); n = 0; byset = C.defaultdict(C.Counter)
    ex = C.defaultdict(list)
    for r in rows:
        if r["reward"] != 0 or not r["patch_chars"] or not r["hit_any"]: continue
        fp, ft = r["f2p"]
        if not ft or fp == ft: continue
        lf = glob.glob(r["dir"] + "/test_outputs/*.log")
        if not lf: continue
        k = classify(open(lf[0], errors="replace").read()); tab[k] += 1; n += 1; byset[lab.get(r["id"], "?")][k] += 1
        if len(ex[k]) < 3: ex[k].append(r["dir"])
    print(f"right file edited, target tests fail: {n} tries")
    for k, v in tab.most_common(): print(f"  {pct(v, n)}  {k}   (hard {pct(byset['hard'][k], sum(byset['hard'].values()))})")
    # infra noise inside tries
    print("\n== connection errors inside tool calls ==")
    by = C.defaultdict(lambda: [0, 0, 0])
    for r in rows:
        ce = sum(("Connection" in e) for e in r["errs"])
        b = by[r["step"]]; b[0] += 1; b[1] += ce > 0; b[2] += r["reward"]
    print("step: share of tries with >=1 connection error")
    print(" ".join(f"{s}:{pct(by[s][1], by[s][0])}" for s in sorted(by)))
    w = [r for r in rows if any("Connection" in e for e in r["errs"])]; wo = [r for r in rows if not any("Connection" in e for e in r["errs"])]
    print(f"with conn errors n={len(w)} solved {pct(sum(r['reward'] for r in w), len(w))} cut {pct(sum(r['cut'] for r in w), len(w))};  without n={len(wo)} solved {pct(sum(r['reward'] for r in wo), len(wo))} cut {pct(sum(r['cut'] for r in wo), len(wo))}")
    # late-step drift without infra
    print("\n== calls / first edit / cut by step, tries WITHOUT connection errors ==")
    for lo, hi in ((1, 8), (9, 17), (18, 21), (22, 25)):
        sub = [r for r in wo if lo <= r["step"] <= hi]
        fe = [r["first_edit"] for r in sub if r["first_edit"]]
        print(f"steps {lo}-{hi} n={len(sub)} calls {st.median([r['ncalls'] for r in sub])} first_edit {st.median(fe)} cut {pct(sum(r['cut'] for r in sub), len(sub))} solved {pct(sum(r['reward'] for r in sub), len(sub))} edit-not-found/try {st.mean(sum('old_string not found' in e for e in r['errs']) for r in sub):.2f} out_tok {st.median([r['out_tok'] or 0 for r in sub])}")
    print("\n== edit failures ==")
    ef = [sum('old_string not found' in e or 'occurs' in e for e in r["errs"]) for r in rows]
    print("tries with >=1 failed edit", pct(sum(x > 0 for x in ef), len(rows)), " >=3", pct(sum(x >= 3 for x in ef), len(rows)))
    for name, f in (("0 failed edits", lambda x: x == 0), ("1-2", lambda x: 1 <= x <= 2), ("3+", lambda x: x >= 3)):
        sub = [r for r, x in zip(rows, ef) if f(x)]
        print(f"  {name:15} n={len(sub)} solved {pct(sum(r['reward'] for r in sub), len(sub))} cut {pct(sum(r['cut'] for r in sub), len(sub))}")
    print("\n== no edit on disk: how those tries ended ==")
    ne = [r for r in rows if not r["patch_chars"]]
    print(len(ne), C.Counter(r["ended"] for r in ne).most_common(), "cut", pct(sum(r['cut'] for r in ne), len(ne)), "edit attempted but all failed", pct(sum(bool(r['edit_failed_only']) for r in ne), len(ne)))
    print("\n== multi-file: edited fraction of reference src files (unsolved, hit_any) ==")
    for g in (2, 3):
        sub = [r for r in rows if (r['gold_n'] == g if g == 2 else r['gold_n'] >= 3) and r['hit_any']]
        print(g, "files: mean files edited", round(st.mean(len(r['mine']) for r in sub), 2), " solved", pct(sum(r['reward'] for r in sub), len(sub)))


def extract_eval(ledger, out_path, *task_files):
    """A test check's ledger -> rows (step from the folder name ..._sNNNN). Run from the repo root of the machine
    that holds the traces. task_files: the task JSONL files (instance_id, patch)."""
    tasks = {}
    for f in task_files:
        for l in open(f):
            t = json.loads(l); tasks[t["instance_id"]] = t
    step = int(re.search(r"_s(\d{4})", ledger).group(1))
    jobs = []
    for l in open(ledger):
        r = json.loads(l)
        jobs.append((r, tasks.get(r["id"], {}), step, ledger))
    with mp.Pool(16) as p:
        rows = [x for x in p.map(one_eval, jobs, chunksize=10) if x]
    with open(out_path, "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    print(len(jobs), "rows", len(rows), "scored", sum("bad" in x for x in rows), "unreadable", sum(not tasks.get(j[0]["id"]) for j in jobs), "without a task")


def compare(*paths):
    """Drift tables (by step range) and the winner/loser comparison over mixed groups, for one or more row files.
    A row file whose rows have kaggle/outside flags (from extract_eval) is split by lane and step instead."""
    def clean(f):
        return [r for r in (json.loads(l) for l in open(f)) if "bad" not in r and not any("Connection" in e for e in r["errs"])]

    def pct(a, b): return f"{a/b:5.1%}" if b else "   - "

    def bucket(r):
        fp, ft = r["f2p"]
        if r["reward"] == 1: return "solved"
        if not r["patch_chars"]: return "no_edit"
        if r["gold_n"] and not r["hit_any"]: return "wrong_file"
        if ft and fp == 0: return "right_0"
        if ft and fp < ft: return "right_some"
        return "other"
    B = ["solved", "right_0", "right_some", "wrong_file", "no_edit", "other"]
    n_failed_edits = lambda r: sum("old_string not found" in e or "occurs" in e for e in r["errs"])

    def line(name, s):
        if not s: return
        m = len(s); c = C.Counter(bucket(r) for r in s); fe = [r["first_edit"] for r in s if r["first_edit"]]
        g = lambda k: st.mean((r["by_tool"] or {}).get(k, 0) for r in s)
        print(f"{name:24} n={m:5} | " + " ".join(pct(c[b], m) for b in B) +
              f" | reads {g('read_file'):5.1f} runs {g('run_command'):4.1f} failed-edits {st.mean(map(n_failed_edits, s)):4.2f}"
              f" ran-test {pct(sum(r['ran_tests'] > 0 for r in s), m)} calls {st.median(r['ncalls'] for r in s):3.0f}"
              f" 1st-edit {st.median(fe) if fe else 0:4.0f} cut {pct(sum(r['cut'] for r in s), m)}")

    feats = {
        "right file (0/1)": lambda r: int(r["hit_any"]), "all ref files edited (0/1)": lambda r: int(r["hit_all"]),
        "failed edits": n_failed_edits, "repeated calls": lambda r: r["repeated"] or 0, "tool calls": lambda r: r["ncalls"],
        "reads": lambda r: (r["by_tool"] or {}).get("read_file", 0), "cut (0/1)": lambda r: int(r["cut"]),
        "submitted (0/1)": lambda r: int((r["submit"] or 0) > 0), "ran a test (0/1)": lambda r: int(r["ran_tests"] > 0),
        "ran python -c (0/1)": lambda r: int(r["ran_pyc"] > 0)}
    print(f"{'':24} {'':7} | " + " ".join(f"{b[:6]:>6}" for b in B) + " |")
    for path in paths:
        rows = clean(path)
        if rows and "kaggle" in rows[0] and not rows[0]["dir"].count("step_"):   # a test-check file
            for k in sorted({(r["kaggle"], r["step"]) for r in rows}):
                line(f"{'kaggle' if k[0] else 'outside'} step {k[1]}", [r for r in rows if (r["kaggle"], r["step"]) == k])
            continue
        top = max(r["step"] for r in rows); w = 10 if top > 30 else 8
        for lo in range(1, top + 1, w):
            line(f"{os.path.basename(path)} {lo}-{lo + w - 1}", [r for r in rows if lo <= r["step"] < lo + w])
        G = C.defaultdict(list)
        for r in rows:
            G[(os.path.basename(r["dir"]).rsplit("_p", 1)[0], r["step"])].append(r)
        mixed = [v for v in G.values() if 0 < sum(r["reward"] for r in v) < len(v)]
        print(f"  mixed groups {len(mixed)} of {len(G)}: winners vs losers (mean per group; groups win>lose / win<lose)")
        for name, f in feats.items():
            wv = [st.mean(f(r) for r in v if r["reward"] == 1) for v in mixed]
            lv = [st.mean(f(r) for r in v if r["reward"] == 0) for v in mixed]
            print(f"    {name:28} {st.mean(wv):7.2f} {st.mean(lv):7.2f}  {sum(a > b for a, b in zip(wv, lv)):4} / {sum(a < b for a, b in zip(wv, lv)):4}")


if __name__ == "__main__":
    {"extract": extract, "extract_eval": extract_eval, "report": report, "compare": compare}[sys.argv[1]](*sys.argv[2:])
