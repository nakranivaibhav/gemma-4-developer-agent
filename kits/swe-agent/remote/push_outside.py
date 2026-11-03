"""Copy what a remote RL box needs to run some outside tasks: their rows (data/outside/pass1.jsonl, whole file), the
outside test ids (data/outside/test_v1/*.ids: the sampler refuses to start without them, its train-only guard) and
their code graph + embedding files (data/outside/{graphs,embeddings}/<stem>.*; the harness shows the code tools only
when both exist). Files already on the box are skipped (rsync).

usage: envs/harness/bin/python -I kits/swe-agent/remote/push_outside.py "<ssh cmd> <user@host>" <remote root> <ids file>...
  e.g. push_outside.py "ssh -i ~/.ssh/vast_rlbox -p 40388" root@1.2.3.4 /root/gm training/rl/pools/outside_e2b_pass1.txt
Prints PUSHED <n tasks> <n files> or the tasks with no graph here.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "kits/swe-agent/outside"))
import outside  # noqa: E402


def main():
    ssh, host, root, *files = sys.argv[1:]
    specs = outside.load_specs(str(ROOT / "data/outside/pass1.jsonl"))
    ids = list(dict.fromkeys(t for f in files for t in Path(f).read_text().split() if t))
    rel, missing = ["data/outside/pass1.jsonl"], []
    rel += [str(f.relative_to(ROOT))                                                       # the sampler's
            for f in sorted((ROOT / "data/outside").glob("test_v*/*.ids"))]
    if len(rel) == 1:                                                    # train-only guard needs the test ids
        sys.exit("PUSH_FAILED no data/outside/test_v1/*.ids here")
    for t in ids:
        stem = outside.graph_stem(specs[t])
        g, e = outside.GRAPH_DIR / f"{stem}.json", outside.EMB_DIR / f"{stem}.npz"
        if g.exists() and e.exists():
            rel += [str(g.relative_to(ROOT)), str(e.relative_to(ROOT))]
        else:
            missing.append(t)
    with tempfile.NamedTemporaryFile("w", suffix=".list") as fh:
        fh.write("\n".join(sorted(set(rel))) + "\n")
        fh.flush()
        r = subprocess.run(["rsync", "-a", "--files-from", fh.name, "-e", ssh, f"{ROOT}/", f"{host}:{root}/"],
                           capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"PUSH_FAILED rsync {r.returncode}: {r.stderr[-400:]}")
    print(f"PUSHED {len(ids) - len(missing)} tasks, {len(set(rel))} files" +
          (f"; NO GRAPH here for {len(missing)}: {missing[:5]}" if missing else ""))


if __name__ == "__main__":
    main()
