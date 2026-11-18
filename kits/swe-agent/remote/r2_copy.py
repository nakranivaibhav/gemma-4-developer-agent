"""Copy files between a box and this machine through the R2 bucket (2026-11-18): a Vast box whose route to this
machine is slow (0.25 MB/s measured, 5 MB/s to Cloudflare) uploads to R2 and this machine downloads from R2.

  put <key prefix> <file> [<file> ...]   upload each file as <key prefix>/<file name>
  get <key prefix> <folder>              download every object under <key prefix>/ into <folder>
  rm  <key prefix>                       delete every object under <key prefix>/

Keys live under sft-arms/ in the bucket of fetch_r2.py; R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY from
the environment (.env here, .env.box on a box).
usage: uv run --no-project --with boto3 python kits/swe-agent/remote/r2_copy.py put te1/adapter a.safetensors b.json
"""
import os
import sys
from pathlib import Path

import boto3
from boto3.s3.transfer import TransferConfig

BUCKET, PREFIX = "gemma4-swe-images", "sft-arms/"


def main(cmd: str, prefix: str, *rest: str) -> None:
    s3 = boto3.client("s3", endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
                      aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
                      aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"], region_name="auto")
    tc = TransferConfig(multipart_chunksize=32 << 20, max_concurrency=8)
    base = PREFIX + prefix.strip("/") + "/"
    keys = [o["Key"] for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=base)
            for o in page.get("Contents", [])]
    if cmd == "put":
        for f in rest:
            s3.upload_file(f, BUCKET, base + Path(f).name, Config=tc)
            print("put", base + Path(f).name, Path(f).stat().st_size)
    elif cmd == "get":
        out = Path(rest[0]); out.mkdir(parents=True, exist_ok=True)
        for k in keys:
            tmp = out / (Path(k).name + ".part")
            s3.download_file(BUCKET, k, str(tmp), Config=tc)
            tmp.replace(out / Path(k).name)
            print("get", k, (out / Path(k).name).stat().st_size)
        if not keys:
            sys.exit(f"nothing under {base}")
    elif cmd == "rm":
        for k in keys:
            s3.delete_object(Bucket=BUCKET, Key=k)
        print("rm", len(keys), "objects under", base)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(*sys.argv[1:])
