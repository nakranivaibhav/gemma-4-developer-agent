"""Per minute: tries waiting to start, running, finished inside a group that is still open. usage: flight.py <run dir>"""
import collections, glob, json, os, re, sys, time, calendar
run = sys.argv[1]
import subprocess
dirs = glob.glob(f"{run}/tries/step_*/*")
BORN = {}
for i in range(0, len(dirs), 500):
    for l in subprocess.run(["stat", "-c", "%W %n", *dirs[i:i + 500]], capture_output=True, text=True).stdout.splitlines():
        b, n = l.split(" ", 1); BORN[n] = float(b)
tries = []
for d in glob.glob(f"{run}/tries/step_*/*"):
    g = d.split("/")[-1].split("_")[2]
    born = BORN[d]
    start = None
    try:
        m = re.search(r"^START \S+ ([0-9.]+)", open(f"{d}/run.log", errors="replace").read(), re.M)
        start = float(m.group(1)) if m else None
    except OSError: pass
    end, excl = None, False
    if os.path.exists(f"{d}/rows.json"):
        end = os.stat(f"{d}/rows.json").st_mtime
        try: excl = bool(json.load(open(f"{d}/rows.json")).get("exclude"))
        except Exception: pass
    tries.append((g, born, start, end, excl))
groups = collections.defaultdict(list)
for t in tries: groups[t[0]].append(t)
gend = {g: (max(t[3] for t in v) if all(t[3] for t in v) else None) for g, v in groups.items()}
t0 = min(t[1] for t in tries); t1 = time.time()
print("minute  queued_not_started  running  done_in_open_group  open_groups")
t = t0 - t0 % 120
while t < t1:
    w = r = dn = 0; og = set()
    for g, born, start, end, excl in tries:
        if born > t: continue
        ge = gend[g]
        if ge is not None and ge <= t: continue
        og.add(g)
        if end is not None and end <= t: dn += 1
        elif start is not None and start <= t: r += 1
        else: w += 1
    print(time.strftime("%H:%M", time.gmtime(t)), f"{w:8d} {r:8d} {dn:8d} {len(og):6d}")
    t += 120
# wait from queue to start, for tries that started
ws = sorted(s - b for _, b, s, _, _ in tries if s)
n = len(ws); print("queue->start s: p50 %d p75 %d p90 %d p99 %d" % tuple(ws[int(n * p)] for p in (.5, .75, .9, .99)))
