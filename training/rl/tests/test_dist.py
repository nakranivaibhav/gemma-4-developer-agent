"""training/rl/dist.py: the segment schedule, the optimizer-state key conversion, and train_batch under torchrun with
2 CPU processes (DDP and FSDP2) against one process (tests/dist_worker.py). On CPU the arithmetic is deterministic, so
the only differences allowed are float summation order (~1e-7)."""
import json
import os
import subprocess
import sys

import pytest
import torch

from training.rl.dist import fqn_to_index, index_to_fqn, schedule


def test_schedule_one_process_keeps_batch_order():
    assert schedule([5, 9, 1], 1, 0) == [0, 1, 2]


def test_schedule_deals_longest_first_and_pads():
    lengths = [5, 9, 1, 7, 3]                       # longest first: 1(9) 3(7) 0(5) 4(3) 2(1)
    r0, r1 = schedule(lengths, 2, 0), schedule(lengths, 2, 1)
    assert r0 == [1, 0, 2] and r1 == [3, 4, None]   # same number of passes; rank 1 ends with a filler
    assert sorted(i for i in r0 + r1 if i is not None) == list(range(5))


def test_schedule_more_ranks_than_segments():
    assert [schedule([4, 2], 4, r) for r in range(4)] == [[0], [1], [None], [None]]


def test_optim_keys_round_trip():
    names = ["a.lora_A", "a.lora_B", "b.lora_A"]
    sd = {"state": {i: {"step": torch.tensor(1.0), "exp_avg": torch.full((2,), float(i))} for i in range(3)},
          "param_groups": [{"lr": 1e-5, "params": [0, 1, 2]}]}
    fqn = index_to_fqn(sd, names)
    assert set(fqn["state"]) == set(names) and fqn["param_groups"][0]["params"] == names
    back = fqn_to_index(fqn, names)
    assert back["param_groups"] == sd["param_groups"]
    assert all(torch.equal(back["state"][i]["exp_avg"], sd["state"][i]["exp_avg"]) for i in range(3))


def test_optim_keys_mismatch_raises():
    sd = {"state": {}, "param_groups": [{"params": [0, 1]}]}
    with pytest.raises(ValueError):
        index_to_fqn(sd, ["only_one"])


def _run(args, out, env):
    r = subprocess.run(args + ["-m", "training.rl.tests.dist_worker"] + out, env=env, capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    d = tmp_path_factory.mktemp("dist")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": os.getcwd()}
    _run([sys.executable], ["none", str(d / "ref")], env)
    for st, n in CASES:
        _run([sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n}"],
             [st, str(d / f"{st}{n}")], env)
    return d


CASES = [("ddp", 2), ("fsdp", 2), ("ddp", 3), ("fsdp", 3)]    # 3: not a power of 2 (the x world gradient sum)


@pytest.mark.parametrize("case", [f"{st}{n}" for st, n in CASES])
def test_n_processes_match_one(runs, case):
    strategy = case
    ref_w, w = torch.load(runs / "ref" / "weights.pt"), torch.load(runs / strategy / "weights.pt")
    assert set(w) == set(ref_w)
    for n in ref_w:
        torch.testing.assert_close(w[n], ref_w[n], rtol=0, atol=1e-6)
    m, ref_m = (json.loads((runs / k / "metrics.json").read_text()) for k in (strategy, "ref"))
    for e, r in zip(m["epochs"], ref_m["epochs"], strict=True):
        assert e["segments"] == r["segments"] == 7           # 7 trained segments: 2 or 3 ranks need filler passes
        assert e["loss"] == pytest.approx(r["loss"], rel=1e-5)
        assert e["grad_norm"] == pytest.approx(r["grad_norm"], rel=1e-5)
    assert m["mismatch"]["n"] == ref_m["mismatch"]["n"]
    torch.testing.assert_close(m["mismatch"]["mean_abs_diff"], ref_m["mismatch"]["mean_abs_diff"], rtol=1e-5, atol=0)
    if case.startswith("fsdp"):
        assert m["fsdp_modules"] >= 3                       # 2 decoder layers + the root really are FSDP2


@pytest.mark.parametrize("case", [f"{st}{n}" for st, n in CASES])
def test_optim_file_single_gpu_layout_and_round_trip(runs, case):
    strategy = case
    ref, o, o2 = (torch.load(runs / k) for k in ("ref/optim.pt", f"{strategy}/optim.pt", f"{strategy}/optim2.pt"))
    assert o["param_groups"] == ref["param_groups"] and set(o["state"]) == set(ref["state"])
    for i, st in ref["state"].items():
        for k in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(o["state"][i][k], st[k], rtol=0, atol=1e-7)
            assert torch.equal(o2["state"][i][k], o["state"][i][k])     # load then save: the same file
