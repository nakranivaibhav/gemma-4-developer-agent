#!/usr/bin/env bash
# Build envs/verl: the harness env (Kaggle's vLLM 0.19.1 / torch 2.10.0 / transformers 5.13.1) plus verl.
#   bash training/verl_ext/env/build_env.sh        (from the repo root; no GPU needed)
# Steps: 1. the harness freeze, exact and --no-deps, as `make env` does; 2. verl's extra imports, resolved with every
# harness package pinned as a constraint, so none of them moves; 3. verl at the repo's pinned commit and TransferQueue,
# both --no-deps (verl's metadata asks transformers < 5.13, which is only the newest version it tested: 5.12.1 in
# verl PR #7973); tensordict 0.10.0 also goes in --no-deps: TransferQueue needs >= 0.10.0, verl caps it at <= 0.10.0,
# and its helper pyvers 0.1.0 asks packaging < 26 while the harness pins packaging 26.3 (a metadata bound only); so
# does datasets 5.1.0: every datasets release caps fsspec (5.1.0 at <= 2026.7.0) below the harness's 2026.9.0, and a
# resolved datasets falls back to 1.1.1, which breaks on pyarrow 25; 4. vLLM's Gemma 4 tool parser patched as in the
# harness env; 5. a freeze of the result next to this script (requirements.lock.txt, also a constraint in step 2 of the
# next build), and a check that the harness pins did not move.
set -euo pipefail
ENV=envs/verl
PY=$ENV/bin/python
HERE=training/verl_ext/env
TMP=$(mktemp -d)                        # the pin lists the steps below read, kept out of the repo
trap 'rm -rf "$TMP"' EXIT
VERL_REV=3c6d9b43b67c74ec343d77874cd8fa6e841523da
TQ_VERSION=0.1.11

[ -x "$PY" ] || uv venv -q --python 3.12 "$ENV"
uv pip install -q --python "$PY" --no-deps --index-strategy unsafe-best-match -r kits/swe-agent/requirements.txt
# the harness pins as name==version, read from the requirements file (not from the env, which a rerun has already grown)
"$PY" -I - kits/swe-agent/requirements.txt > "$TMP/harness_pins.txt" <<'PYEOF'
import sys
for line in open(sys.argv[1]):
    line = line.split("#", 1)[0].strip()
    if not line or line.startswith("-"):
        continue
    if line.endswith(".whl"):                      # data/external/wheelhouse/<name>-<version>-<tags>.whl
        name, ver = line.rsplit("/", 1)[-1].split("-")[:2]
        line = f"{name}=={ver}"
    print(line)
PYEOF
# the last lock, when there is one, is a constraint too: a rebuild reproduces it (delete it to re-resolve on purpose)
LOCK_C=()
if [ -f "$HERE/requirements.lock.txt" ]; then
  grep '==' "$HERE/requirements.lock.txt" > "$TMP/lock_pins.txt"
  LOCK_C=(-c "$TMP/lock_pins.txt")
fi
uv pip install -q --python "$PY" --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu128 -c "$TMP/harness_pins.txt" "${LOCK_C[@]}" \
  -r "$HERE/requirements.in"
uv pip install -q --python "$PY" --no-deps "verl @ git+https://github.com/volcengine/verl@$VERL_REV" \
  "TransferQueue==$TQ_VERSION" tensordict==0.10.0 pyvers==0.1.0 \
  datasets==5.1.0
# vLLM 0.19.1's Gemma 4 tool-argument parser can loop forever on a stray "]"; patch it as the harness env is
# (kits/swe-agent/remote/box_setup.sh), so verl's server parses tool calls as run 9's did. The installed file is a
# hardlink into uv's cache: give it its own copy first, or the patch would also edit the cache every env is built from.
PARSER=$("$PY" -I -c "import importlib.util as u; print(u.find_spec('vllm.tool_parsers.gemma4_tool_parser').origin)")
cp -p "$PARSER" "$PARSER.own" && mv -f "$PARSER.own" "$PARSER"
"$PY" -I kits/swe-agent/serve/patch_gemma4_parser.py
"$PY" -I kits/swe-agent/serve/patch_gemma4_parser.py --check
uv pip list --python "$PY" --format freeze > "$HERE/requirements.lock.txt"   # name==version, every package
"$PY" -I - "$TMP/harness_pins.txt" "$HERE/requirements.lock.txt" <<'PYEOF'
import sys
def pins(path):
    out = {}
    for line in open(path):
        line = line.strip()
        if "==" in line:
            name, ver = line.split("==", 1)
            out[name.lower().replace("_", "-")] = ver
        elif " @ " in line:
            name, url = line.split(" @ ", 1)
            out[name.lower().replace("_", "-")] = url
    return out
before, after = pins(sys.argv[1]), pins(sys.argv[2])
moved = {k: (v, after.get(k)) for k, v in before.items() if after.get(k) != v and "@" not in v}
print(f"harness packages {len(before)}, now {len(after)} packages, moved {len(moved)}")
for k, (a, b) in sorted(moved.items()):
    print(f"  MOVED {k}: {a} -> {b}")
sys.exit(1 if moved else 0)
PYEOF
uv pip check --python "$PY" || true
