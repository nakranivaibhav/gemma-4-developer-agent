"""Patch the endless loop in vLLM 0.19.1's Gemma 4 tool-argument parser (2026-10-29), LOCAL envs only.

The bug (Kaggle forum 745138 / 746336; fixed upstream in vLLM #41991, first in v0.21.0; the scorer pins 0.19.1):
in `_parse_gemma4_array`, the bare-value branch scans to the next "," or "]". When the array content has a stray
"]" at its top level (e.g. the model writes `[[ a] , b ]]`), the scan makes no progress, an empty value is appended
and the loop repeats forever: one API-server thread at 100% CPU, the list (and RSS) growing without bound. Every
request then hangs. It stopped test_v1_base after 141 calls (2026-10-29, RSS 35 GB when killed) and pass1_resume5
(2026-10-27, 83 GB, OOM took the session down).

The patch: when that branch makes no progress, skip the stray character and log GEMMA4_PARSER_STALL. Only inputs
that hang the unpatched server are affected, so every result of a run that logs no stall is what the scorer's
parser would give; each logged stall is a call that would have hung the scorer (count them in the serve log).

usage: envs/harness/bin/python -I kits/swe-agent/serve/patch_gemma4_parser.py [--check | --revert]
  (no flag) patch in place (idempotent), keeping the original as <file>.orig
  --check   say whether the installed parser is patched; exit 1 if not
  --revert  restore the original
"""
import hashlib
import shutil
import sys
from pathlib import Path

import vllm.tool_parsers.gemma4_tool_parser as mod

F = Path(mod.__file__)
ORIG_SHA = "682b2152b76c031df9c58c3ffbb5b243945be5d8957ebdce00faef1b9de6b889"   # the 0.19.1 wheel's file (forum 745138)
MARK = "GEMMA4_PARSER_STALL"
OLD = """        # Bare value
        else:
            val_start = i
            while i < n and arr_str[i] not in (",", "]"):
                i += 1
            if partial and i >= n:
                break
            items.append(_parse_gemma4_value(arr_str[val_start:i]))
"""
NEW = """        # Bare value
        else:
            val_start = i
            while i < n and arr_str[i] not in (",", "]"):
                i += 1
            if i == val_start:  # local patch (kits/swe-agent/serve/patch_gemma4_parser.py): a stray "]" made no
                logger.warning("GEMMA4_PARSER_STALL stray %r at %d of %d", arr_str[i], i, n)   # progress: 0.19.1
                i += 1                                                                          # loops forever here
                continue
            if partial and i >= n:
                break
            items.append(_parse_gemma4_value(arr_str[val_start:i]))
"""


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    text = F.read_text()
    patched = MARK in text
    if "--check" in sys.argv:
        print(f"{F}: {'patched' if patched else 'NOT patched'}")
        sys.exit(0 if patched else 1)
    orig = F.with_name(F.name + ".orig")
    if "--revert" in sys.argv:
        if orig.exists():
            shutil.copy2(orig, F)
        print(f"reverted: {sha(F)[:16]}")
        return
    if patched:
        print(f"already patched: {F}")
        return
    if sha(F) != ORIG_SHA:
        sys.exit(f"{F} is not the 0.19.1 file this patch was written for (sha {sha(F)[:16]}); not patching")
    if text.count(OLD) != 1 or "logger = init_logger" not in text:
        sys.exit("expected code not found; not patching")
    shutil.copy2(F, orig)
    F.write_text(text.replace(OLD, NEW))
    for c in F.parent.glob("__pycache__/gemma4_tool_parser*.pyc"):
        c.unlink()
    print(f"patched {F} (original kept as {orig.name})")


if __name__ == "__main__":
    main()
