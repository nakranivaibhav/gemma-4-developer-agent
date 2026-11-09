"""verl extensions for Gemma 4 RL (docs/async_rl.md). Layout:

    patches/   our changes to verl, one file per verl part (registry.py is the machinery)
    ops/       plain torch code the patches call, no verl imports
    config/    hydra run files and groups (section 5)
    env/       the verl env build (envs/verl is the venv, local)
    ref/       the frozen reference every phase compares against (phase 0)
    tests/     one test file per part
    main.py    launches a run

verl imports this package in every process when VERL_USE_EXTERNAL_MODULES=training.verl_ext (at the end of
verl/__init__.py), so importing it applies every registered patch. The repo root must be on each Ray worker's path;
main.py puts it on PYTHONPATH before Ray starts.
"""
from training.verl_ext.patches import apply_all

APPLIED = apply_all()
