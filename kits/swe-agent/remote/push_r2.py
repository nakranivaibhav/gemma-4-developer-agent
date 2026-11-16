"""Upload local files to the rented-box bucket (gemma4-swe-images/rl-box/) and add them to its SHA256SUMS, so that
fetch_r2.py brings them onto the next box. The reverse of fetch_r2.py: a bucket key maps to a repo path the same way
(models/<m>/... <-> data/external/models/<m>/..., staged/... <-> data/staged/..., data/... and the rest as is).
A file already in the bucket with the same hash is skipped. SHA256SUMS is rewritten once, after every upload worked.

usage (repo root): uv run --no-project --with boto3 python kits/swe-agent/remote/push_r2.py <key> [<key> ...]
  a key may be a directory prefix, e.g. models/gemma-4-e4b-it-qat-w4a16-ct (every file under its local directory)
"""
import hashlib
import sys
from pathlib import Path

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "teacher"))
import envfile  # noqa: E402

BUCKET, PREFIX = "gemma4-swe-images", "rl-box/"


def local_path(key: str) -> Path:
    if key.startswith("models/") or key.startswith("adapters/"):
        return Path("data/external") / key
    if key.startswith("staged/"):
        return Path("data") / key
    return Path(key)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    envfile.load()
    s3 = boto3.client("s3", endpoint_url=f"https://{envfile.get_key('R2_ACCOUNT_ID')}.r2.cloudflarestorage.com",
                      aws_access_key_id=envfile.get_key("R2_ACCESS_KEY_ID"),
                      aws_secret_access_key=envfile.get_key("R2_SECRET_ACCESS_KEY"), region_name="auto",
                      config=Config(request_checksum_calculation="when_required",
                                    response_checksum_validation="when_required", retries={"max_attempts": 10}))
    sums = {}
    for line in s3.get_object(Bucket=BUCKET, Key=PREFIX + "SHA256SUMS")["Body"].read().decode().splitlines():
        h, key = line.split("  ", 1)
        sums[key] = h
    keys = []
    for arg in sys.argv[1:]:
        p = local_path(arg.rstrip("/"))
        if p.is_dir():
            keys += [arg.rstrip("/") + "/" + str(f.relative_to(p)) for f in sorted(p.rglob("*")) if f.is_file()]
        elif p.is_file():
            keys.append(arg)
        else:
            sys.exit(f"no local file or directory for {arg} ({p})")
    tc = TransferConfig(multipart_threshold=64 << 20, multipart_chunksize=64 << 20, max_concurrency=8)
    for key in keys:
        p = local_path(key)
        h = sha256(p)
        if sums.get(key) == h:
            print(f"same in bucket: {key}", flush=True)
            continue
        print(f"upload {key} ({p.stat().st_size / 1e9:.2f} GB)", flush=True)
        s3.upload_file(str(p), BUCKET, PREFIX + key, Config=tc)
        sums[key] = h
    body = "".join(f"{sums[k]}  {k}\n" for k in sorted(sums))
    s3.put_object(Bucket=BUCKET, Key=PREFIX + "SHA256SUMS", Body=body.encode())
    print(f"PUSH_R2_DONE {len(keys)} files, SHA256SUMS {len(sums)} entries", flush=True)


if __name__ == "__main__":
    main()
