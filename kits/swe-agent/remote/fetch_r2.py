"""Pull a rented box's data from R2 (gemma4-swe-images/rl-box/, uploaded by runs/r2_rlbox/upload.py, 2026-10-31) into
the repo layout, checking every file against the bucket's SHA256SUMS. Files already in place with the right hash
are skipped, so a rerun only fetches what is missing.

Roles: gpu    = model server + trainer box: model weights, competition wheelhouse (the harness env, vLLM 0.19.1), adapter
       trainer = a trainer-only box (multi-GPU tests): model weights only
       docker = sandbox + harness box: the above minus the model, plus the sandbox image tar, tasks, wheels, pool
                snapshots, graphs and embeddings (the graph tools switch on only when both files exist)

usage (repo root): uv run --no-project --with boto3 python kits/swe-agent/remote/fetch_r2.py gpu|trainer|docker|all
env: R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY; FETCH_SKIP: key prefixes to leave on R2, space-separated
     (an E4B box skips "models/", the E2B weights)
"""
import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config

BUCKET, PREFIX = "gemma4-swe-images", "rl-box/"
ZERO_ADAPTER = "agents/rl_start_e2b_zero/adapters/main_lora"   # same file as runs/rl/base_init/adapter (sha 760298aa)
ROLES = {"gpu": ("models/", "wheelhouse/", "adapters/"),
         "trainer": ("models/",),
         "docker": ("wheelhouse/", "adapters/", "staged/", "data/"),
         "all": ("models/", "wheelhouse/", "adapters/", "staged/", "data/")}   # one box doing both (the load test VM)


def local_paths(key: str) -> list[str]:
    """R2 key under rl-box/ -> repo-relative destination(s)."""
    if key.startswith("models/"):
        return ["data/external/" + key]
    if key.startswith("wheelhouse/"):
        return ["data/external/" + key]
    if key.startswith("adapters/base_init/"):
        name = key.rsplit("/", 1)[1]
        out = ["runs/rl/base_init/adapter/" + name]
        if name == "adapter_model.safetensors":           # the agent folder's adapter_config.json is in git
            out.append(f"{ZERO_ADAPTER}/{name}")
        return out
    if key.startswith("staged/"):
        return ["data/" + key]
    return [key]                                            # data/... keeps its own path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main(role: str) -> None:
    s3 = boto3.client("s3", endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
                      aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
                      aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"], region_name="auto",
                      config=Config(request_checksum_calculation="when_required",
                                    response_checksum_validation="when_required", retries={"max_attempts": 10}))
    sums = {}
    for line in s3.get_object(Bucket=BUCKET, Key=PREFIX + "SHA256SUMS")["Body"].read().decode().splitlines():
        h, key = line.split("  ", 1)
        sums[key] = h
    skip = tuple(os.environ.get("FETCH_SKIP", "").split())      # key prefixes this box does not need
    want = sorted(k for k in sums if k.startswith(ROLES[role]) and not (skip and k.startswith(skip)))
    tc = TransferConfig(multipart_threshold=64 << 20, multipart_chunksize=64 << 20, max_concurrency=8)

    def one(key: str) -> tuple[str, str]:
        dests = [Path(d) for d in local_paths(key)]
        first = dests[0]
        if not (first.exists() and sha256(first) == sums[key]):
            first.parent.mkdir(parents=True, exist_ok=True)
            tmp = first.with_name(first.name + ".part")
            s3.download_file(BUCKET, PREFIX + key, str(tmp), Config=tc)
            if sha256(tmp) != sums[key]:
                tmp.unlink()
                return key, "SHA_MISMATCH"
            tmp.replace(first)
        for d in dests[1:]:
            d.parent.mkdir(parents=True, exist_ok=True)
            if not (d.exists() and sha256(d) == sums[key]):
                d.write_bytes(first.read_bytes())
        return key, "ok"

    bad = []
    with ThreadPoolExecutor(8) as ex:
        for i, (key, status) in enumerate(ex.map(one, want), 1):
            if status != "ok":
                bad.append(key)
            if status != "ok" or i % 25 == 0 or i == len(want):
                print(f"{i}/{len(want)} {status} {key}", flush=True)
    if bad:
        sys.exit(f"FETCH_FAILED {len(bad)} files: {bad[:5]}")
    print(f"FETCH_DONE role={role} files={len(want)}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ROLES:
        sys.exit(__doc__)
    main(sys.argv[1])
