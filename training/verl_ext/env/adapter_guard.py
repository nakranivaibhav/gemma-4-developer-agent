"""Proof that an eval ran the model we meant: the trained adapter, the zero start adapter, or the base model.

2026-11-15 (user): "be super sure that whenever we test we are using the trained adapter in place and not the base
model" - another session had measured the base model by mistake. A zero-init LoRA (lora_B all zeros, the RL start
point) IS the base model, so "an adapter is loaded" is not enough: the weights themselves are read.

  python3 -I adapter_guard.py files   <agent_dir> trained|zero|base   adapter file vs what the eval claims
  python3 -I adapter_guard.py server  <agent_dir> <port>              the server lists that adapter and serves this folder's weights
  python3 -I adapter_guard.py capture <agent_dir> <capture.jsonl.gz>... every request asked for it

Each prints one ADAPTER_GUARD line and exits 1 on any mismatch. Stdlib only (runs on any box, any env).
"""
import array
import gzip
import hashlib
import json
import os
import re
import sys
import urllib.request
from pathlib import Path


def declared_adapter(agent):
    m = re.search(r"^adapter:\s*(\S+)", (Path(agent) / "agent.yaml").read_text(), re.M)
    return m.group(1) if m else None


def lora_b_nonzero(path):
    """(number of lora_B tensors, how many hold any nonzero value). Signs ignored: -0.0 counts as zero."""
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
        base = 8 + n
        total = nonzero = 0
        for name, meta in header.items():
            if name == "__metadata__" or "lora_B" not in name:
                continue
            total += 1
            s, e = meta["data_offsets"]
            f.seek(base + s)
            raw = f.read(e - s)
            width = {"BF16": 2, "F16": 2, "F32": 4}[meta["dtype"]]
            vals = array.array("H" if width == 2 else "I", raw)
            mask = 0x7FFF if width == 2 else 0x7FFFFFFF
            nonzero += any(v & mask for v in vals)
    return total, nonzero


def files(agent, expect):
    name = declared_adapter(agent)
    if expect == "base":
        ok = name is None
        return ok, f"base model: agent declares {'no adapter' if ok else 'adapter ' + name + ' (expected none)'}"
    if name is None:
        return False, f"expected a {expect} adapter, agent.yaml declares none (the base model would run)"
    st = Path(agent) / "adapters" / name / "adapter_model.safetensors"
    if not st.is_file():
        return False, f"adapter {name}: {st} missing"
    md5 = hashlib.md5(st.read_bytes()).hexdigest()[:10]
    total, nz = lora_b_nonzero(st)
    kind = "zero" if nz == 0 else "trained"
    msg = f"adapter {name} md5 {md5}: {nz} of {total} lora_B tensors nonzero -> {kind}"
    return total > 0 and kind == expect, msg + ("" if kind == expect else f" (expected {expect})")


def server(agent, port, models=None):
    """The server lists the adapter AND serves this agent folder's weights (another session's server or tunnel may
    hold the port: 2026-11-15, a foreign ssh forward on 8300 answered with another run's main_lora)."""
    name = declared_adapter(agent)
    if models is None:
        models = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10))["data"]
    ids = [m["id"] for m in models]
    if name is None:
        return True, f"server {port} serves {ids} (no adapter declared)"
    if name not in ids:
        return False, f"server {port} serves {ids}: adapter {name} NOT LISTED"
    root = next((m.get("root") for m in models if m["id"] == name), None) or ""
    mine, served = Path(agent) / "adapters" / name / "adapter_model.safetensors", Path(root) / "adapter_model.safetensors"
    if not os.path.isfile(served):                      # os.path: False on a path we may not read (/root/...)
        return False, f"server {port} serves adapter {name} from {root}, not a folder on this machine: NOT OUR SERVER"
    same = hashlib.md5(served.read_bytes()).hexdigest() == hashlib.md5(mine.read_bytes()).hexdigest()
    return same, f"server {port} serves {ids}: adapter {name} listed, weights at {root} " + (
        "are the agent folder's" if same else f"DIFFER from {mine}")


def capture(agent, paths):
    name = declared_adapter(agent)
    counts = {}
    for p in paths:
        with gzip.open(p, "rt") as fh:
            for line in fh:
                try:
                    m = json.loads(line)["request"]["model"]
                except (ValueError, KeyError, TypeError):
                    continue
                counts[m] = counts.get(m, 0) + 1
    n = sum(counts.values())
    good = counts.get(name, 0) if name else sum(v for k, v in counts.items() if k.startswith("/") or "gemma" in k)
    return n > 0 and good == n, f"{n} requests over {len(paths)} captures, models {counts}; expected {name or 'the base model'}"


def main():
    cmd, agent = sys.argv[1], sys.argv[2]
    if cmd == "files":
        if sys.argv[3] not in ("trained", "zero", "base"):
            sys.exit(f"ADAPTER_GUARD FAIL expect must be trained, zero or base, got {sys.argv[3]!r}")
        ok, msg = files(agent, sys.argv[3])
    elif cmd == "server":
        ok, msg = server(agent, sys.argv[3])
    elif cmd == "capture":
        ok, msg = capture(agent, sys.argv[3:])
    else:
        sys.exit(f"ADAPTER_GUARD FAIL unknown command {cmd}")
    print(f"ADAPTER_GUARD {'OK' if ok else 'FAIL'} {cmd}: {msg}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
