"""Numbers from a load test (kits/swe-agent/remote/loadtest.sh): runs/lt/ (gold ladder, box monitor) and runs/lt_r_*
(real rollouts). Kaggle and outside tasks are told apart by docker_image in data/lt/mixed.jsonl.

Gold rung: seconds per task (mean, p90) by kind, resolved, and two throughputs:
  steady = tasks * 60 / mean seconds per task (all of a rung's tasks start together, so tasks = sandboxes at once)  (tasks/min if K sandboxes are kept busy; what a prefetching RL loop sees)
  batch  = tasks done * 60 / rung wall time (all start together, so the slowest task's tail is in it)
Rollout: tries, solved, errors, wall time, per-try setup / agent / verify from the runner's START epoch, its RESULT rows
and the capture's per-call times; vLLM running / waiting / KV from server_metrics.log; the box from runs/lt/sys.csv.
usage (repo root, on the box or after copying runs/lt* home):
  python3 kits/swe-agent/remote/loadtest_summary.py              full report
  python3 kits/swe-agent/remote/loadtest_summary.py rung <dir> <t0> <t1>   -> "steady_tpm resolved n ram_pct disk_pct"
  python3 kits/swe-agent/remote/loadtest_summary.py ram <t0> <t1>          -> peak RAM % in that window
"""
import gzip
import os
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

RUNS = Path(os.environ.get("LT_RUNS", "runs"))   # LT_RUNS=runs/lt_vast reads a copy brought home
LT = RUNS / "lt"
OUTSIDE = {r["instance_id"] for r in map(json.loads, open("data/lt/mixed.jsonl")) if r.get("docker_image")}


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")


def ram_total() -> float:
    box = LT / "box.txt"
    if box.exists():
        m = re.search(r"ram_gb=(\d+)", box.read_text())
        if m:
            return float(m.group(1))
    return int(Path("/proc/meminfo").read_text().split()[1]) / 1024 ** 2


def sys_rows(t0: float, t1: float) -> list[dict]:
    f = LT / "sys.csv"
    if not f.exists():
        return []
    lines = f.read_text().splitlines()
    head = lines[0].split(",")
    rows = [dict(zip(head, r.split(","))) for r in lines[1:] if r.count(",") == len(head) - 1]
    return [r for r in rows if t0 <= float(r["epoch"]) <= t1 + 15]


def sys_stats(t0, t1) -> dict:
    rows = sys_rows(t0, t1)
    if not rows:
        return {}
    tot = ram_total()
    busy = [float(r["busy_cores"] or 0) for r in rows]
    return {"busy_mean": st.fmean(busy), "busy_max": max(busy),
            "ram_pct": 100 * max(tot - float(r["mem_avail_gb"]) for r in rows) / tot,
            "disk_pct": max(float(r["disk_used_pct"]) for r in rows),
            "containers": max(int(r["containers"]) for r in rows)}


def gold_rows(d: Path) -> list[dict]:
    out = []
    for f in d.rglob("gold.jsonl"):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("kind", "gold") == "gold":
                    out.append(r)
    return out


def rung(d: Path, t0: float, t1: float) -> tuple[float, int, int, dict]:
    rows = gold_rows(d)
    secs = [r["seconds"] for r in rows if isinstance(r.get("seconds"), (int, float))]
    tpm = len(secs) * 60 / st.fmean(secs) if secs else 0.0   # sandboxes at once = tasks in the rung (48 per copy)
    return tpm, sum(bool(r.get("resolved")) for r in rows), len(rows), sys_stats(t0, t1)


def kind_line(rows, name):
    s = [r["seconds"] for r in rows if isinstance(r.get("seconds"), (int, float))]
    ok = sum(bool(r.get("resolved")) for r in rows)
    return f"{name} {ok}/{len(rows)} ok, s/task mean {st.fmean(s):.0f} p90 {q(s, .9):.0f}" if s else f"{name} n/a"


def gold_report() -> None:
    dirs = [d for d in LT.glob("gold_*") if (d / "window.txt").exists() or d.name == "gold_warmup"]
    if not dirs:
        return
    print("GOLD (no model; half Kaggle pool, half outside)")
    w = LT / "gold_warmup"
    if w.exists():
        rows = gold_rows(w)
        print(f"  warm-up 50 at once, all vCPUs: {kind_line([r for r in rows if r['id'] not in OUTSIDE], 'kaggle')} | "
              f"{kind_line([r for r in rows if r['id'] in OUTSIDE], 'outside')}")
    key = lambda d: tuple(-int(x) for x in re.findall(r"\d+", d.name))  # noqa: E731
    for d in sorted((d for d in dirs if d.name != "gold_warmup"), key=lambda d: (key(d)[0], -key(d)[1])):
        win = (d / "window.txt").read_text().split(maxsplit=4)
        t0, t1, v, k = float(win[0]), float(win[1]), win[2], win[3]
        wall = win[4].strip() if len(win) > 4 else ""
        tpm, ok, n, s = rung(d, t0, t1)
        rows = gold_rows(d)
        batch = n * 60 / max(t1 - t0, 1)
        print(f"  v={v:>3} k={k:>3}: steady {tpm:6.1f} tasks/min, batch {batch:5.1f}/min, wall {(t1 - t0) / 60:4.1f} min | "
              f"{kind_line([r for r in rows if r['id'] not in OUTSIDE], 'kaggle')} | "
              f"{kind_line([r for r in rows if r['id'] in OUTSIDE], 'outside')}")
        if s:
            print(f"           busy cores mean {s['busy_mean']:.0f} max {s['busy_max']:.0f} of {v} | RAM peak {s['ram_pct']:.0f}% | "
                  f"disk peak {s['disk_pct']:.0f}% | containers max {s['containers']}" + (f" | STOPPED: {wall}" if wall else ""))


def server_stats(log: Path) -> str:
    if not log.exists():
        return ""
    run, wait, kv = [], [], []
    for line in log.read_text().splitlines():
        m = dict(re.findall(r"vllm:(\w+)\{[^}]*\}=([\d.e+-]+)", line))
        if "num_requests_running" in m:
            run.append(float(m["num_requests_running"]))
            wait.append(float(m.get("num_requests_waiting", 0)))
            kv.append(100 * float(m.get("kv_cache_usage_perc", m.get("gpu_cache_usage_perc", 0))))
    if not run:
        return ""
    return (f"vLLM running mean {st.fmean(run):.0f} max {max(run):.0f} | waiting mean {st.fmean(wait):.1f} "
            f"max {max(wait):.0f} | KV mean {st.fmean(kv):.1f}% max {max(kv):.1f}%")


def rollout(prefix: str, t0: float, t1: float, v: str, k: str) -> None:
    starts, rows = {}, {}
    for rd in sorted(RUNS.glob(f"{prefix}_p*")):
        log = rd / "run.log"
        if not log.exists():
            continue
        for line in log.read_text().splitlines():
            if line.startswith("START ") and len(line.split()) == 3:
                _, tid, t = line.split()
                starts[f"{rd.name}/{tid}"] = float(t)
            elif line.startswith("RESULT "):
                r = json.loads(line[7:])
                rows[f"{rd.name}/{r['id']}"] = r
    calls = defaultdict(list)
    cap = RUNS / prefix / "requests.jsonl.gz"
    if cap.exists():
        with gzip.open(cap, "rt") as fh:
            for line in fh:
                try:
                    c = json.loads(line)
                except (json.JSONDecodeError, EOFError):
                    continue
                if c.get("rollout_id"):
                    calls[c["rollout_id"]].append(float(c["utc"]))
    print(f"  {prefix} ({k} tries at once, {v} vCPUs, wall {(t1 - t0) / 60:.1f} min)")
    for name, keep in (("kaggle", lambda i: i not in OUTSIDE), ("outside", lambda i: i in OUTSIDE)):
        sel = {key: r for key, r in rows.items() if keep(r["id"])}
        setup, agent, verify, wall = [], [], [], []
        for key, r in sel.items():
            if key not in starts or "wall_seconds" not in r:
                continue
            wall.append(r["wall_seconds"])
            c = calls.get(key)
            if c:
                setup.append(min(c) - starts[key])
                agent.append(max(c) - min(c))
                verify.append(starts[key] + r["wall_seconds"] - max(c))
        solved = sum(1 for r in sel.values() if r.get("resolved_kaggle"))
        errs = sum(1 for r in sel.values() if r.get("error") or ("required test" not in str(r.get("harness_error") or "required test")))

        def m(xs):
            return f"mean {st.fmean(xs):.0f} p90 {q(xs, .9):.0f}" if xs else "n/a"
        print(f"    {name:7s} {len(sel)} tries, solved {solved}, errors {errs} | s/try setup {m(setup)} | agent {m(agent)} | "
              f"verify {m(verify)} | wall {m(wall)}")
    sv = server_stats(RUNS / prefix / "server_metrics.log")
    if sv:
        print("    " + sv)
    s = sys_stats(t0, t1)
    if s:
        print(f"    busy cores mean {s['busy_mean']:.0f} max {s['busy_max']:.0f} of {v} | RAM peak {s['ram_pct']:.0f}% | "
              f"disk peak {s['disk_pct']:.0f}% | containers max {s['containers']}")


def main() -> None:
    if (LT / "box.txt").exists():
        print("BOX " + (LT / "box.txt").read_text().strip())
    log = RUNS / "logs" / "loadtest.log"   # harness_error "N required test(s) not passed" (outside) = unsolved, not an error
    lines = log.read_text().splitlines() if log.exists() else []
    for line in lines:
        if line.startswith(("LT_PULL_DONE", "LT_CPUS", "LT_WALL", "LT_GUARD", "LT_SKIP")):
            print(line[:180])
    gold_report()
    ro = LT / "rollouts.txt"
    if ro.exists():
        print("REAL ROLLOUTS (zero-init adapter, plain decoding, Kaggle clock)")
        for line in ro.read_text().splitlines():
            p, t0, t1, v, k = line.split()[:5]
            rollout(p, float(t0), float(t1), v, k)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "rung":
        tpm, ok, n, s = rung(Path(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]))
        print(f"{tpm:.1f} {ok} {n} {s.get('ram_pct', 0):.0f} {s.get('disk_pct', 0):.0f}")
    elif len(sys.argv) > 1 and sys.argv[1] == "ram":
        print(f"{sys_stats(float(sys.argv[2]), float(sys.argv[3])).get('ram_pct', 100):.0f}" if len(sys.argv) > 3 else "100")
    else:
        main()
