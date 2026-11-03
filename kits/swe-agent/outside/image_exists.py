"""Check that Docker Hub images exist without pulling them (2026-11-02): one anonymous HEAD on the manifest per image.
HEAD requests do not count against Docker Hub's pull limit. Gold runs once failed on images that were never published
(404), so check before choosing tasks.

usage: python3 kits/swe-agent/outside/image_exists.py IMAGES_FILE   # one image per line ("name" or "name:tag")
Prints "<image>\tok|missing|error:<code>" per line.
"""
import json
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ACCEPT = ", ".join(["application/vnd.docker.distribution.manifest.v2+json",
                    "application/vnd.docker.distribution.manifest.list.v2+json",
                    "application/vnd.oci.image.index.v1+json", "application/vnd.oci.image.manifest.v1+json"])


def check(image):
    name, _, tag = image.removeprefix("docker.io/").partition(":")
    tag = tag or "latest"
    if "/" not in name:
        name = "library/" + name
    try:
        with urllib.request.urlopen(f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{name}:pull",
                                    timeout=30) as r:
            tok = json.load(r)["token"]
        req = urllib.request.Request(f"https://registry-1.docker.io/v2/{name}/manifests/{tag}", method="HEAD",
                                     headers={"Authorization": f"Bearer {tok}", "Accept": ACCEPT})
        with urllib.request.urlopen(req, timeout=30) as r:
            return image, "ok" if r.status == 200 else f"error:{r.status}"
    except urllib.error.HTTPError as e:
        return image, "missing" if e.code in (401, 404) else f"error:{e.code}"
    except Exception as e:
        return image, f"error:{type(e).__name__}"


if __name__ == "__main__":
    imgs = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    import os
    with ThreadPoolExecutor(int(os.environ.get("WORKERS", "8"))) as ex:
        for img, st in ex.map(check, imgs):
            print(f"{img}\t{st}", flush=True)
