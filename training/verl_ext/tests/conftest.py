"""Run with the verl env: envs/verl/bin/python -m pytest training/verl_ext/tests
GPU tests carry @pytest.mark.gpu and skip unless VERL_GPU_TESTS=1; with it set, too little free GPU memory
(VERL_GPU_TESTS_MB, or a test's own @pytest.mark.gpu(mb=N)) stops the run instead of skipping.
Big CPU tests (two full E4B copies in RAM, ~35 GB) carry @pytest.mark.big and skip unless VERL_BIG_TESTS=1."""
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
CONFIG = ROOT / "training/verl_ext/config"


def gpu_free_mb() -> int:
    """Free memory of the GPU the tests run on, cuda:0: the first of CUDA_VISIBLE_DEVICES (GPU 0 when unset)."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    first = "0" if visible is None else visible.split(",")[0].strip()
    if not first:
        return 0
    try:
        out = subprocess.check_output(["nvidia-smi", f"--id={first}", "--query-gpu=memory.free",
                                       "--format=csv,noheader,nounits"])
        return int(out.split()[0])
    except Exception:
        return 0


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: needs a free GPU (set VERL_GPU_TESTS=1)")
    config.addinivalue_line("markers", "big: needs ~35 GB of free RAM (set VERL_BIG_TESTS=1)")


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """Runs after -k and -m have deselected, so only the tests that will run count. Markers are read with
    get_closest_marker and iter_markers: a parametrize id named "gpu" or "big" must not count. With VERL_GPU_TESTS=1 a
    GPU test never skips quietly: too little free memory (or no nvidia-smi) stops the session.
    A test that needs more than VERL_GPU_TESTS_MB says so with @pytest.mark.gpu(mb=N); with several gpu marks (a
    module's and the test's own) the largest counts. gpu_free_mb() reads cuda:0, the GPU the tests use."""
    if os.environ.get("VERL_BIG_TESTS") != "1":
        skip_big = pytest.mark.skip(reason="big CPU test: set VERL_BIG_TESTS=1 (~35 GB free RAM)")
        for item in items:
            if item.get_closest_marker("big"):
                item.add_marker(skip_big)
    gpu = [item for item in items if item.get_closest_marker("gpu")]
    if not gpu:
        return
    floor = int(os.environ.get("VERL_GPU_TESTS_MB", "20000"))

    def need(item) -> int:
        return max([floor, *(m.kwargs.get("mb", 0) for m in item.iter_markers("gpu"))])

    if os.environ.get("VERL_GPU_TESTS") != "1":
        for item in gpu:
            item.add_marker(pytest.mark.skip(reason=f"GPU test: set VERL_GPU_TESTS=1 (needs {need(item)} MB free "
                                                    "on one GPU)"))
        return
    free = gpu_free_mb()
    short = [item for item in gpu if need(item) > free]
    if short:
        raise pytest.UsageError(f"VERL_GPU_TESTS=1 but cuda:0 has {free} MB free; {len(short)} test(s) need "
                                f"up to {max(map(need, short))} (VERL_GPU_TESTS_MB, or the test's gpu(mb=...)), "
                                f"e.g. {short[0].nodeid}: deselect them with -k on this GPU")


@contextmanager
def _one_rank(backend: str):
    """A one-rank process group on a free port; the environment and working directory are restored after."""
    import socket

    import torch.distributed as dist
    keys = ("MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE", "LOCAL_RANK")
    saved, cwd = {k: os.environ.get(k) for k in keys}, os.getcwd()
    if not dist.is_initialized():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK="0", WORLD_SIZE="1", LOCAL_RANK="0")
        dist.init_process_group(backend)
    try:
        yield
    finally:
        dist.destroy_process_group()
        os.chdir(cwd)
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@pytest.fixture(scope="module")
def one_rank_group():
    """A one-rank gloo group for verl's engine on the CPU."""
    with _one_rank("gloo"):
        yield


@pytest.fixture(scope="module")
def one_gpu_group():
    """A one-rank group as verl's workers start it (gloo for CPU tensors, NCCL for GPU tensors), on GPU 0. Without
    PYTORCH_CUDA_ALLOC_CONF, as in verl's workers: torch reads it once, when CUDA starts here, and train_step.py sets
    it on import, which would hide whether patch T17 switches expandable segments on."""
    import torch

    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    torch.cuda.set_device(0)
    with _one_rank("cpu:gloo,cuda:nccl"):
        yield
