"""test_v4 (119 Kaggle + 81 outside tasks x 2 tries, Kaggle clock) for one adapter, ON a rented GPU box while an RL
run trains on its other GPUs (docs/async_rl.md, the 8-GPU run of 2026-11-14). As runs/test_v4_base/eval.sh (the
Kaggle lane) and runs/rl/longrun/outside_eval.py (the outside lane, images pulled per chunk and removed after), with
three changes for a box that is not this machine:
- the model server is already up (box_probe.sh starts it on the probe GPU at SERVE_PORT): hist.sh runs with
  REMOTE_SERVE=1, so it neither stops nor starts a vLLM, and the GPU wait/hold of training/rl/gpu.py is off (the
  trainer's GPUs are busy by design);
- every sandbox, both lanes, is on the rented Docker host behind DOCKER_HOST (a socket or port forwarded to it over ssh);
- the host's free disk is read over ssh from DOCK (its ssh alias), and kept above FLOOR_GB for the run's own pulls.
Scoring: training/rl/reward.classify, as loop._eval; both the in-clock count and the at-cut count are written.

usage (repo root, on the box): DOCKER_HOST=unix://<sock>|tcp://127.0.0.1:<port> DOCK=gm-dock SERVE_PORT=8200 \\
    uv run python kits/swe-agent/remote/box_eval.py <agent_dir> <model_dir> <name> [adapter_dir]
-> runs/rl/<name>/eval_p0000/eval.json, and an EVAL_DONE line.  env CONC (default 32): tries at once.
env LANES (default "kaggle outside"): the lanes to run, e.g. LANES=kaggle to redo only the Kaggle lane under a new name.
Also runs ON the Docker host itself (dock_kaggle.sh, the Kaggle lane): DOCKER_HOST=unix:///var/run/docker.sock, the model
server reached through a reverse tunnel at SERVE_PORT, and the harness env's python instead of uv.
"""
import glob
import hashlib
import json
import os
import re
import urllib.request
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(os.path.abspath(__file__)).parents[3]
sys.path.insert(0, str(ROOT))
os.environ["REMOTE_SERVE"] = "1"                         # hist.sh: use the server at SERVE_PORT, start none
import training.rl.config as C  # noqa: E402
import training.rl.loop as L  # noqa: E402
from training.rl import publish, reward, rollout  # noqa: E402

L.gpu.wait_free = lambda *a, **k: None                   # the trainer holds the other GPUs on purpose
# Free disk kept on the Docker host, and compressed GB of outside test images per chunk (a chunk waits for
# FLOOR_GB + 3 x its GB free). The run's sampler keeps its own image cache down to its floor (50 GB + 15 GB per pull in
# flight) and evicts from it when short, so free disk sits near ~100-200 GB while it trains: with 150 + 3 x 40 the
# outside lane of e4b_m2's step-10 check waited at 212 GB free (2026-11-15). 81 images, 132 GB, 4.3 GB at most.
FLOOR_GB = float(os.environ.get("FLOOR_GB", "40"))
CHUNK_GB = float(os.environ.get("CHUNK_GB", "20"))
CONC = int(os.environ.get("CONC", "32"))
DOCK = os.environ.get("DOCK", "gm-dock")
LANES = os.environ.get("LANES", "kaggle outside").split()
KIDS = os.environ.get("KAGGLE_IDS", "data/outside/test_v4/test_v4_kaggle.ids")   # another list: a smoke test
KJSONL = "data/outside/test_v4/test_v4_kaggle.jsonl"
OIDS, OJSONL = "data/outside/test_v4/test_v4_outside.ids", "data/outside/test_v4/test_v4_outside.jsonl"


# The adapter guard (2026-11-15: another session found a test that silently ran the base model). The server at
# SERVE_PORT also serves the base model under its own name, so a request naming that model gets base weights and no
# error. Before the eval: the agent's adapter name must be served, from a folder whose weights are byte-equal to the
# agent's. After it: every request the log proxy saw must name that adapter.
def adapter_name(agent_dir):
    m = re.search(r"^adapter:\s*(\S+)", (Path(agent_dir) / "agent.yaml").read_text(), re.M)
    return m.group(1) if m else None


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_served_adapter(agent_dir):
    name = adapter_name(agent_dir)
    port = os.environ.get("SERVE_PORT", "8200")
    served = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30))["data"]
    if name is None:
        print(f"ADAPTER_CHECK no adapter in {agent_dir}/agent.yaml: this eval runs the BASE model", flush=True)
        return None
    roots = [m.get("root") for m in served if m["id"] == name]
    assert roots, f"ADAPTER_CHECK the server at :{port} does not serve {name!r} (serves {[m['id'] for m in served]})"
    want = md5(Path(agent_dir) / "adapters" / name / "adapter_model.safetensors")
    got = md5(Path(roots[0]) / "adapter_model.safetensors")
    assert got == want, f"ADAPTER_CHECK the server's {name!r} ({roots[0]}) is not this agent's adapter: {got} != {want}"
    print(f"ADAPTER_CHECK served {name!r} from {roots[0]}, weights md5 {want[:12]} = the agent's", flush=True)
    return name


def requests_by_model(name):
    """Model names on every request the log proxy recorded for this eval's runs (runs/rl_<name>_*/proxy_settings.jsonl)."""
    c = {}
    for f in glob.glob(str(ROOT / f"runs/rl_{name}_*/proxy_settings.jsonl")):
        for line in open(f):
            try:
                m = json.loads(line).get("model")
            except ValueError:
                continue
            c[m] = c.get(m, 0) + 1
    return c


def log(s):
    print(f"BOX_EVAL {time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime())} {s}", flush=True)


def full(img):
    return img if ":" in img.rsplit("/", 1)[-1] else img + ":latest"


def docker(*args):
    return subprocess.run(["docker", *args], capture_output=True, text=True)


def compressed_gb(img):
    p = docker("manifest", "inspect", "-v", img)
    d = json.loads(p.stdout)
    d = d[0] if isinstance(d, list) else d
    m = d.get("OCIManifest") or d.get("SchemaV2Manifest")
    return sum(x["size"] for x in m["layers"]) / 1e9


def free_gb():
    # DOCK=localhost (the harness runs on the Docker host itself, clock_eval WHERE=dock): read the disk directly, the
    # host holds no ssh key for itself (e4b_small1_s0005o, 2026-11-17: the ssh gave nothing and ended the eval)
    # DOCKER_DF_PATH: a path on the disk that holds the Docker images (a local run whose data-root is elsewhere)
    df = f"df --output=avail -B1G {os.environ.get('DOCKER_DF_PATH', '/var/lib/docker')} | tail -1"
    cmd = ["bash", "-c", df] if DOCK in ("localhost", "127.0.0.1") else ["ssh", "-o", "BatchMode=yes", DOCK, df]
    for _ in range(5):
        out = subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
        if out:
            return float(out)
        time.sleep(10)
    raise RuntimeError(f"df on {DOCK} gave no output 5 times")


def pull(img):
    for wait in (0, 60, 180):
        time.sleep(wait)
        if docker("pull", "-q", img).returncode == 0:
            return True
    return False


def part(lp, rows_oc, ids, run_ids):
    rows, oc = rows_oc
    ok = [o for o in oc if not o.excluded]
    return {"tasks": len(ids), "tries": len(rows), "expected": 2 * len(ids), "excluded": len(rows) - len(ok),
            "solved_in_clock": sum(o.reward for o in ok),
            "solved_at_cut": sum(reward.classify(r, "at_cut").reward for r, o in zip(rows, oc) if not o.excluded),
            "cut": sum(o.kind == "cut" for o in oc),
            "rate": round(sum(o.reward for o in ok) / len(ok), 4) if ok else None, "run_ids": run_ids}


def outside(lp, sd, name):
    image = {}
    for line in open(ROOT / OJSONL):
        r = json.loads(line)
        image[r["instance_id"]] = full(r["docker_image"])
    ids = rollout.task_ids(OIDS)
    sizes_f = sd / "image_gb.json"
    sizes = json.loads(sizes_f.read_text()) if sizes_f.exists() else {}
    with ThreadPoolExecutor(8) as ex:
        for img, gb in zip(todo := sorted({image[t] for t in ids} - set(sizes)), ex.map(compressed_gb, todo)):
            sizes[img] = gb
    sizes_f.write_text(json.dumps(sizes, indent=0))
    chunks, cur, cur_gb, seen = [], [], 0.0, set()
    for t in sorted(ids, key=lambda t: image[t]):
        add = 0 if image[t] in seen else sizes[image[t]]
        if cur and cur_gb + add > CHUNK_GB:
            chunks.append(cur)
            cur, cur_gb, seen = [], 0.0, set()
            add = sizes[image[t]]
        cur.append(t)
        seen.add(image[t])
        cur_gb += add
    chunks.append(cur)
    log(f"outside: {len(ids)} tasks, {len(sizes)} images, {sum(sizes.values()):.0f} GB compressed, {len(chunks)} chunks")
    env = rollout.outside_env(lp.cfg.eval)
    pulled_f, ratio, run_ids = sd / "pulled.txt", 3.0, []
    for k, chunk in enumerate(chunks):
        imgs = sorted({image[t] for t in chunk})
        missing = [i for i in imgs if docker("image", "inspect", i).returncode != 0]
        while (f := free_gb()) < FLOOR_GB + ratio * sum(sizes[i] for i in missing):
            log(f"chunk {k}: {f:.0f} GB free, need {FLOOR_GB + ratio * sum(sizes[i] for i in missing):.0f}; waiting 5 min")
            time.sleep(300)
        with open(pulled_f, "a") as fh:
            fh.write("".join(i + "\n" for i in missing))         # recorded before the pull: cleanup sees every one
        with ThreadPoolExecutor(4) as ex:
            bad = [i for i, ok in zip(missing, ex.map(pull, missing)) if not ok]
        log(f"chunk {k}/{len(chunks)}: {len(chunk)} tasks, pulled {len(missing) - len(bad)} of {len(missing)} "
            f"(failed: {bad}), {free_gb():.0f} GB free")
        rr = lp._rollout_tasks(f"rl_{name}_f{k:04d}", sd, chunk, 2, f"rl={name} eval=outside chunk={k}", env)
        run_ids += rr.run_ids
        removed = [i for i in missing if docker("rmi", i).returncode == 0]
        left = [i for i in pulled_f.read_text().split() if i not in removed]
        pulled_f.write_text("".join(i + "\n" for i in left))
    return part(lp, lp._scored(run_ids), ids, run_ids)


def main():
    agent, model, name = sys.argv[1:4]
    adapter = sys.argv[4] if len(sys.argv) > 4 else None
    sock = os.environ.get("DOCKER_HOST", "")
    assert sock.startswith(("unix://", "tcp://")), "DOCKER_HOST must be the socket or port forwarded to the Docker host"
    cfg = C.load("training/configs/rl_e2b_v4.yaml", [
        f"name={name}", f"base_agent={agent}", f"model.model_dir={model}", f"eval.tasks={KIDS}", "eval.tries=2",
        f"eval.kaggle_jsonl={KJSONL}", f"eval.outside_tasks={OIDS}", f"eval.outside_jsonl={OJSONL}",
        f"eval.outside_docker_host={sock}", f"eval.outside_remote={DOCK}", f"rollout.concurrency={CONC}",
        f"rollout.docker_host={sock}", "trainer.num_processes=1", f"sampling.outside_concurrency={min(32, CONC // 2)}"])
    lp = L.Loop(cfg, log=log)
    lp.ledger.parent.mkdir(parents=True, exist_ok=True)
    lp.ledger.touch()
    sd = lp.dir / "eval_p0000"
    shutil.rmtree(sd / "agent", ignore_errors=True)
    sd.mkdir(parents=True, exist_ok=True)
    if adapter:
        sha = publish.make_agent(C.ROOT / agent, C.ROOT / adapter, sd / "agent")
    else:
        shutil.copytree(C.ROOT / agent, sd / "agent", ignore=shutil.ignore_patterns("__pycache__"))
        sha = None
    want = check_served_adapter(sd / "agent")
    print(f"EVAL_START agent={agent} adapter={adapter} model={model} {L.utc()}", flush=True)
    kids = rollout.task_ids(KIDS)
    # every Kaggle task's repo snapshot must be on this box (2026-11-14: 25 of 129 were, and 94 tries failed one by one)
    gone = [t for t in kids if not any((ROOT / f"data/snapshots/{t}{e}").exists() for e in (".tar.gz", ".tgz"))]
    assert "kaggle" not in LANES or not gone, f"{len(gone)} Kaggle snapshots missing from data/snapshots, e.g. {gone[:3]}"
    parts = {}
    if "kaggle" in LANES:
        rr = lp._rollout_tasks(f"rl_{name}_e0000", sd, kids, 2, f"rl={name} eval=kaggle",
                               {"TASKS_JSONL": str(C.ROOT / KJSONL)})
        parts["kaggle"] = part(lp, lp._scored(rr.run_ids), kids, rr.run_ids)
    if "outside" in LANES:
        parts["outside"] = outside(lp, sd, name)
    tot = {x: sum(p[x] for p in parts.values()) for x in ("tries", "expected", "excluded", "solved_in_clock",
                                                          "solved_at_cut", "cut")}
    n_ok = tot["tries"] - tot["excluded"]
    out = {**tot, "rate": round(tot["solved_in_clock"] / n_ok, 4) if n_ok else None, "parts": parts, "agent": agent,
           "adapter": adapter, "policy_sha": sha, "model": model, "test": "test_v4", "served_adapter": want,
           "requests_by_model": requests_by_model(name)}
    (sd / "eval.json").write_text(json.dumps(out))
    other = {m: n for m, n in out["requests_by_model"].items() if m != want}
    if want and (other or not out["requests_by_model"]):
        print(f"ADAPTER_CHECK_FAILED requests not on {want!r}: {other or 'no proxy log found'} - scores NOT valid "
              f"(runs/rl/{name}/eval_p0000/eval.json kept for inspection)", flush=True)
        sys.exit(3)
    print(f"ADAPTER_CHECK all {sum(out['requests_by_model'].values())} requests on {want!r}", flush=True)
    keys = ("tries", "excluded", "solved_in_clock", "solved_at_cut", "cut", "rate")
    print("EVAL_DONE " + json.dumps({x: out[x] for x in keys}) + " " +
          json.dumps({p: {x: d[x] for x in keys} for p, d in parts.items()}), flush=True)


if __name__ == "__main__":
    main()
