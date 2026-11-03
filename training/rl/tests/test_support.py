"""Support scoring (model.score_support topk_topp, logprob.support_logp), CPU.

(a) the keep mask: against a pure-torch transcription of vLLM 0.19.1's apply_top_k_top_p_pytorch here, and against
    vLLM's own functions in envs/harness (vllm_keep_check.py, a subprocess: that env has vLLM, not pytest);
(b) value and gradient against dense autograd of log_softmax over the masked support;
(c) chunk boundaries change nothing; (d) a sampled token outside the trainer's S; (e) with top_k >= vocab and
top_p = 1 it is the full softmax. Plus the config, rollout-env and train_batch plumbing of the mode.
"""
import json
import subprocess
from types import SimpleNamespace

import pytest
import torch

from training.rl.logprob import STAT_KEYS, TIE_EXTRA, support_keep, support_logp, vllm_logits
from training.rl.tests.conftest import ROOT
from training.rl.tests.support_rows import rows

HARNESS = ROOT / "envs/harness/bin/python"


def vllm_pytorch_keep(z, k, p):
    """vLLM 0.19.1 apply_top_k_top_p_pytorch, transcribed: the kept tokens of z (n, V) at the sampling temperature."""
    s, i = z.sort(dim=-1, descending=False)
    kk = min(k, z.shape[1])
    s = s.masked_fill(s < s[:, z.shape[1] - kk][:, None], float("-inf"))
    if p < 1.0:
        cs = s.softmax(-1).cumsum(-1)
        m = cs <= 1 - torch.tensor(p)
        m[:, -1] = False
        s = s.masked_fill(m, float("-inf"))
    return torch.isfinite(torch.empty_like(z).scatter_(1, i, s))


def ours(z, k, p):
    vals, idx = z.topk(min(k + TIE_EXTRA, z.shape[1]), dim=-1)
    return torch.zeros_like(z, dtype=torch.bool).scatter_(1, idx, support_keep(vals, k, p))


def tie_superset(z, a, b):
    """a keeps all of b plus only tokens tied with b's smallest kept logit (the documented tie-group rule)."""
    extra = a & ~b
    return not (b & ~a).any() and bool(extra.any()) and bool((z[extra] == z[b].min()).all())


@pytest.mark.parametrize("case", [c for c, *_ in rows()])
def test_keep_mask_matches_vllm_rule(case):
    (z, k, p), = [(z, k, p) for c, z, k, p in rows() if c == case]
    a, b = ours(z, k, p), vllm_pytorch_keep(z, k, p)
    for r in range(z.shape[0]):
        assert torch.equal(a[r], b[r]) or tie_superset(z[r], a[r], b[r]), (case, r, int(a[r].sum()), int(b[r].sum()))
    if case == "one_token":
        assert (a.sum(-1) == 1).all()
    if case == "kth_ties_p1":
        assert (a.sum(-1) == 70).all()                 # ranks 60..69 tie with the 64th: all kept, as vLLM does
    if case in ("random", "p_one", "k_ge_vocab", "small_k_p", "one_token", "kth_ties_p1"):
        assert torch.equal(a, b)                      # no exact ties at the cut: identical


@pytest.mark.skipif(not HARNESS.exists(), reason="envs/harness (vLLM) not present")
def test_keep_mask_matches_vllm_itself():
    out = subprocess.run([str(HARNESS), "-I", str(ROOT / "training/rl/tests/vllm_keep_check.py")], cwd=ROOT,
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    res = [json.loads(line) for line in out.stdout.splitlines() if line.startswith("{")]
    keep = [r for r in res if r["impl"] == "pytorch_cpu"]
    assert keep and keep[0]["mismatch"] == 0 and keep[0]["equal"] + keep[0]["tie_superset"] == keep[0]["rows"], keep
    samp = [r for r in res if r["impl"].startswith("sampler")]
    assert samp and all(r["same_ids"] == r["rows"] and r["processed_is_log_softmax_of_kept"] for r in samp), samp


# ------------------------------------------------------------------ value and gradient
T0, CAP = 0.7, 30.0


def full_keep(z, k, p):
    """support_keep on the whole sorted row: every tie is in reach (independent of select_support's widening)."""
    vals, idx = z.sort(dim=-1, descending=True)
    return torch.zeros_like(z, dtype=torch.bool).scatter_(1, idx, support_keep(vals, k, p))


def dense(h, W, y, k, p, T=T0, cap=CAP):
    """Reference: S on vLLM's chain (vllm_logits of x = h W^T) by full_keep, + y if outside; the value is the
    log_softmax over S of the fp32 logits (cap/T) tanh(x/cap), by plain autograd."""
    x = h @ W.T
    with torch.no_grad():
        S = full_keep(vllm_logits(x.detach(), T, cap), k, p)
        S[torch.arange(len(y)), y.clamp_min(0)] = True
    z = (cap / T) * torch.tanh(x.float() / cap)
    lp = torch.log_softmax(z.masked_fill(~S, float("-inf")), -1).gather(1, y.clamp_min(0)[:, None])[:, 0]
    return lp * (y >= 0), S


def problem(n=24, V=50, d=8, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    h = (torch.randn(n, d, generator=g) * 2).to(dtype).requires_grad_()
    W = torch.randn(V, d, generator=g).to(dtype)
    y = torch.randint(0, V, (n,), generator=g)
    y[::5] = -100
    return h, W, y


def check(h, W, y, k, p, chunk=512, atol=1e-5):
    """support_logp against dense(): value, gradient (weighted, like adv * ratio), |S|; -> stats."""
    w = torch.randn(len(y), generator=torch.Generator().manual_seed(1))
    h1 = h.detach().clone().requires_grad_()
    lp, st = support_logp(h1, W, y, T0, CAP, k, p, chunk=chunk)
    g, = torch.autograd.grad((w * lp).sum(), h1)
    h2 = h.detach().clone().requires_grad_()
    ref, S = dense(h2, W, y, k, p)
    g_ref, = torch.autograd.grad((w * ref).sum(), h2)
    assert torch.allclose(lp, ref, atol=atol), (lp - ref).abs().max()
    assert torch.allclose(g, g_ref, atol=atol), (g - g_ref).abs().max()
    m = y >= 0
    assert (lp[~m] == 0).all() and (g[~m] == 0).all()
    assert torch.equal(st["size"][m], S[m].sum(-1).float())
    assert g_ref.abs().max() > 1e-3                    # the comparison is not between two zeros
    return st


@pytest.mark.parametrize("k,p", [(5, 0.9), (10, 0.5), (64, 0.95), (3, 1.0)])
def test_value_and_gradient_match_dense_autograd(k, p):
    h, W, y = problem()
    st = check(h, W, y, k, p, chunk=7)
    assert set(st) == set(STAT_KEYS)


@pytest.mark.parametrize("chunk", [1, 5])
def test_gradient_with_chunk_one_and_a_fully_masked_chunk(chunk):
    h, W, y = problem(n=20, V=60)
    y[:5] = -100        # chunk 5: the whole first chunk is unscored; chunk 1: every unscored row is its own chunk
    check(h, W, y, 10, 0.9, chunk=chunk)


def eye_problem(z):
    """Logits z (n, V) as hidden states with W = I: x = h W^T = z exactly (fp32), so constructed ties stay ties."""
    V = z.shape[1]
    g = torch.Generator().manual_seed(2)
    y = torch.randint(0, V, (z.shape[0],), generator=g)
    y[1::4] = z[1::4].argmax(-1)
    y[::7] = -100
    return z.float().clone().requires_grad_(), torch.eye(V), y


@pytest.mark.parametrize("case", ["kth_ties", "kth_ties_p1", "bf16_ties"])
def test_gradient_on_tie_rows(case):
    """Ties at the k-th logit (kth_ties*) and tie groups straddling the top-p cut (bf16_ties): value and gradient
    against dense autograd over the same S."""
    (z, k, p), = [(z, k, p) for c, z, k, p in rows() if c == case]
    h, W, y = eye_problem(z * T0)                      # rows() are logits at T; x / T is softcapped below: ties stay
    check(h, W, y, k, p)


def overflow_rows(V=300):
    """63 distinct top logits, then 36 tokens tied with the 64th value: 99 tokens >= the k-th value, more than
    k + TIE_EXTRA = 80, so the first top-k pass cannot see them all."""
    z = torch.full((3, V), -10.0)
    z[:, :63] = torch.linspace(3.0, 2.0, 63)
    z[:, 63:99] = 1.0
    z[1, 0] = 40.0                                     # row 1: one dominant token, the top-p cut is far above the tie
    return z


def test_tie_overflow_rows_keep_every_tie_and_flag_only_when_the_cut_reaches_it():
    z = overflow_rows()
    h, W, _ = eye_problem(z)
    y = torch.tensor([98, 0, 98])                      # the last tied token: inside S only if every tie is kept
    lp, st = support_logp(h, W, y, T0, CAP, 64, 1.0)
    zt = vllm_logits(z, T0, CAP)
    want = vllm_pytorch_keep(zt, 64, 1.0).sum(-1)      # vLLM's PyTorch rule keeps every tie: 99 (row 1 too, p = 1)
    assert want.tolist() == [99, 99, 99] and st["size"].tolist() == [99.0, 99.0, 99.0]
    assert st["outside"].tolist() == [0.0, 0.0, 0.0] and st["tie_overflow"].tolist() == [1.0, 1.0, 1.0]
    check(h, W, y, 64, 1.0)
    lp, st = support_logp(h, W, y, T0, CAP, 64, 0.95)  # row 1: |S| = 1, the cut never reaches the tie: not flagged
    assert st["size"][1] == 1 and st["tie_overflow"][1] == 0 and st["tie_overflow"][0] == 1
    assert st["size"][0] == 99                         # rows 0/2: the cut falls inside the tie group, kept whole
    check(h, W, y, 64, 0.95)


def test_singleton_support_gives_exactly_zero_value_and_gradient():
    """|S| = 1 (vLLM keeps only y): log pi_S(y) = 0 and d/dh = 0 bitwise, whatever the advantage."""
    V = 50
    h = torch.zeros(4, V)
    h[:, 7] = 25.0
    h.requires_grad_()
    y = torch.full((4,), 7)
    lp, st = support_logp(h, torch.eye(V), y, T0, CAP, 64, 0.95)
    assert (st["size"] == 1).all() and (lp == 0).all()
    g, = torch.autograd.grad((torch.tensor([3.0, -2.0, 1.0, -7.0]) * lp).sum(), h)
    assert (g == 0).all()


def test_chunk_boundaries_change_nothing():
    h, W, y = problem(n=40, V=300)
    out = []
    for chunk in (3, 1024):
        h1 = h.detach().clone().requires_grad_()
        lp, st = support_logp(h1, W, y, T0, CAP, 64, 0.95, chunk=chunk)
        g, = torch.autograd.grad(lp.sum(), h1)
        out.append((lp.detach(), g, st))
    (a, ga, sa), (b, gb, sb) = out
    # fp32 CPU matmuls of 3 vs 40 rows may round differently in the last bit, nothing more
    assert torch.allclose(a, b, atol=1e-5, rtol=1e-6) and torch.allclose(ga, gb, atol=1e-5, rtol=1e-6)
    for key in STAT_KEYS:
        assert torch.allclose(sa[key], sb[key], atol=1e-4, rtol=1e-6), key   # entropies: lse - sum(pi z), ~40-sized terms
    assert torch.equal(sa["size"], sb["size"]) and torch.equal(sa["outside"], sb["outside"])


def test_sampled_token_outside_the_support_is_added_and_counted():
    h, W, _ = problem(n=6, V=200)
    zt = vllm_logits(h.detach() @ W.T, T0, CAP)
    y = zt.argsort(-1)[:, 0].clone()                  # the least likely token: never in the top-5
    y[0] = zt[0].argmax()                             # one inside
    lp, st = support_logp(h, W, y, T0, CAP, 5, 0.9)
    assert st["outside"].tolist() == [0.0] + [1.0] * 5
    S = full_keep(zt, 5, 0.9)
    z = (CAP / T0) * torch.tanh(h.detach() @ W.T / CAP)
    for r in range(1, 6):
        z_s = torch.cat([z[r][S[r]], z[r, y[r]][None]])
        assert torch.isclose(lp[r], z[r, y[r]] - z_s.logsumexp(0), atol=1e-5)
        assert st["size"][r] == S[r].sum() + 1
    check(h, W, y, 5, 0.9)


def test_full_support_equals_the_full_softmax():
    h, W, y = problem(V=80)
    lp, st = support_logp(h, W, y, T0, CAP, 1000, 1.0)
    z = (CAP / T0) * torch.tanh(h @ W.T / CAP)
    full = torch.log_softmax(z, -1).gather(1, y.clamp_min(0)[:, None])[:, 0] * (y >= 0)
    assert torch.allclose(lp, full, atol=1e-5)
    g, = torch.autograd.grad(lp.sum(), h)
    g_ref, = torch.autograd.grad(full.sum(), h)
    assert torch.allclose(g, g_ref, atol=1e-5)
    m = y >= 0
    assert torch.allclose(st["log_z"][m], torch.zeros(int(m.sum())), atol=1e-5)
    assert torch.allclose(st["ent_s"][m], st["ent_full"][m], atol=1e-4) and (st["outside"] == 0).all()


def test_support_logprob_is_at_least_the_full_one_and_stats_are_sane():
    h, W, y = problem(V=500, seed=3)
    lp, st = support_logp(h, W, y, T0, CAP, 64, 0.95)
    full = torch.log_softmax((CAP / T0) * torch.tanh(h @ W.T / CAP), -1).gather(1, y.clamp_min(0)[:, None])[:, 0]
    full = full * (y >= 0)
    m = y >= 0
    assert (lp[m] >= full[m] - 1e-6).all() and (st["log_z"][m] <= 1e-6).all()
    assert torch.allclose((lp - full)[m], -st["log_z"][m], atol=1e-5)           # the gap IS -log Z_S (y in S)


def test_vllm_logits_is_vllms_chain_in_the_head_dtype():
    """bf16: softcap in bf16 (x / cap, tanh, * cap: LogitsProcessor), then fp32 / T (Sampler.apply_temperature)."""
    x = (torch.randn(4, 300, generator=torch.Generator().manual_seed(5)) * 20).bfloat16()
    want = (torch.tanh(x / 30.0) * 30.0).float() / torch.tensor(0.7, dtype=torch.float32)
    got = vllm_logits(x, 0.7, 30.0)
    assert got.dtype == torch.float32 and torch.equal(got, want)
    assert not torch.equal(got, (30.0 / 0.7) * torch.tanh(x.float() / 30.0))   # not the fp32 value path


def test_bf16_gradient_matches_a_straight_through_reference():
    """bf16 W and h (the real model): S on vLLM's bf16 chain, value from the same bf16 matmul, gradient checked
    against a straight-through reference (value from that bf16 matmul, gradient through an fp32 matmul). A backward
    that is wrong only for bf16 (scaled, zero, sign-flipped) fails here."""
    h, W, y = problem(n=40, V=200, d=16)
    h16, W16 = h.detach().bfloat16().requires_grad_(), W.bfloat16()
    w = torch.randn(len(y), generator=torch.Generator().manual_seed(4))
    lp, _ = support_logp(h16, W16, y, T0, CAP, 10, 0.9)
    g, = torch.autograd.grad((w * lp).sum(), h16)
    h32 = h16.detach().float().requires_grad_()
    x16 = h16.detach() @ W16.T
    lin = h32 @ W16.float().T
    x = lin + (x16.float() - lin).detach()
    with torch.no_grad():
        S = full_keep(vllm_logits(x16, T0, CAP), 10, 0.9)
        S[torch.arange(len(y)), y.clamp_min(0)] = True
    z = (CAP / T0) * torch.tanh(x / CAP)
    ref = torch.log_softmax(z.masked_fill(~S, float("-inf")), -1).gather(1, y.clamp_min(0)[:, None])[:, 0] * (y >= 0)
    g_ref, = torch.autograd.grad((w * ref).sum(), h32)
    assert lp.dtype == torch.float32 and torch.allclose(lp.detach(), ref.detach(), atol=1e-5)
    assert g.dtype == torch.bfloat16 and g.shape == h16.shape
    rel = (g.float() - g_ref).abs().max() / g_ref.abs().max()
    assert rel < 1e-2, rel                             # bf16 output rounding: ~2e-3


def test_trainable_lm_head_is_refused():
    h, W, y = problem()
    with pytest.raises(NotImplementedError, match="frozen"):
        support_logp(h, W.requires_grad_(), y, T0, CAP, 5, 0.9)
    with pytest.raises(ValueError):
        support_logp(h, W.detach(), y, T0, CAP, 0, 0.9)


# ------------------------------------------------------------------ plumbing
BASE = {"name": "t", "init_adapter": "runs/rl/base_init/adapter", "base_agent": "agents/rl_start_e2b_zero",
        "rollout": {"tasks": "fastapi_14463", "tries": 4, "concurrency": 8}}


def cfg(**model):
    from training.rl import config as C
    return C.from_dict({**BASE, "model": model})


def test_config_mode_reads_sampler_settings_from_the_agent():
    c = cfg()
    assert c.model.score_support == "full" and c.logprobs_mode == "raw_logprobs"
    c = cfg(score_support="topk_topp")
    assert (c.top_k, c.top_p, c.temperature, c.logprobs_mode) == (64, 0.95, 0.7, "processed_logprobs")
    with pytest.raises(ValueError, match="score_support"):
        cfg(score_support="topk")
    from training.rl import config as C
    with pytest.raises(ValueError, match="top_k"):     # this agent's sampling.yaml leaves top_k to the model default
        C.from_dict({**BASE, "base_agent": "agents/r09_e2b_8tool_sft", "model": {"score_support": "topk_topp"}})


def test_only_the_training_rollout_server_reports_processed_logprobs(tmp_path, monkeypatch):
    from training.rl import rollout
    monkeypatch.setenv("MODEL_EXTRA", "--hf-overrides '{}'")
    c = cfg(score_support="topk_topp")
    env = rollout.hist_env(c, tmp_path, tmp_path / "l", "x", train_rollout=True)
    assert env["MODEL_EXTRA"] == "--hf-overrides '{}' --logprobs-mode processed_logprobs"
    assert rollout.hist_env(c, tmp_path, tmp_path / "l", "x")["MODEL_EXTRA"] == "--hf-overrides '{}'"   # eval/scan
    assert rollout.hist_env(cfg(), tmp_path, tmp_path / "l", "x", train_rollout=True)["MODEL_EXTRA"] == \
        "--hf-overrides '{}'"                                                                   # full mode: raw
    log = tmp_path / "serve.log"
    assert rollout.served_logprobs_mode(log) is None
    log.write_text("x\nCMD python -m vllm ... --max-num-seqs 8 --logprobs-mode processed_logprobs\n")
    assert rollout.served_logprobs_mode(log) == "processed_logprobs"
    log.write_text("CMD python -m vllm ... --max-num-seqs 8\n")
    assert rollout.served_logprobs_mode(log) == "raw_logprobs"
    log.write_text("CMD a --logprobs-mode processed_logprobs\nCMD b\n")
    with pytest.raises(RuntimeError, match="different"):
        rollout.served_logprobs_mode(log)


def test_train_batch_support_mode_metrics():
    """A fake scorer with Scorer's contract in support mode: no raw pass is asked for, the mismatch is lp - old_logp
    (all targets, and on old_logp < 0 only), and the per-token stats of the trained targets come back as the support
    block: outside, |S| = 1 share, tie_overflow all counted on the trained targets only."""
    from training.rl.batch import Batch
    from training.rl.train_step import train_batch

    class Fake:
        def __init__(self):
            self.w = torch.nn.Parameter(torch.zeros(()))
            self.last, self.raw_asked = None, []

        def __call__(self, ids, mask, temperature, raw=False):
            self.raw_asked.append(raw)
            n = len(ids) - 1
            lp = (torch.full((n,), -0.5) + self.w) * torch.tensor(mask[1:], dtype=torch.float32)
            pos = torch.arange(n)
            self.last = {"outside": (pos == 1).float(), "log_z": -pos.float() / 100, "ent_s": torch.full((n,), 2.0),
                         "ent_full": torch.full((n,), 3.0), "size": torch.where(pos == 2, 3.0, 1.0),
                         "tie_overflow": (pos == 2).float()}
            return lp, None

    f = Fake()
    segs = [{"rollout_id": "a", "adv": 1.0, "ids": [1, 2, 3, 4], "mask": [0, 1, 1, 1], "old_logp": [None, 0.0, -0.6, -0.5]},
            {"rollout_id": "b", "adv": -1.0, "ids": [1, 5, 6], "mask": [0, 0, 1], "old_logp": [None, None, -0.5]}]
    b = Batch("x", 2, 4, segs, logprobs_mode="processed_logprobs")
    algo = SimpleNamespace(policy_loss="vanilla", loss_agg_mode="seq-mean-token-sum-norm", loss_scale_factor=16.0,
                           clip_ratio_low=0.2, clip_ratio_high=0.2, clip_ratio_c=3.0, ppo_epochs=1)
    opt = torch.optim.SGD([f.w], lr=0.0)
    out = train_batch(f, [f.w], opt, b, algo, 0.7, 1e9, log_mismatch=True, device="cpu", support="topk_topp")
    assert f.raw_asked == [False, False] and out["score_support"] == "topk_topp"
    mm = out["mismatch"]                                # d = -0.5 - old: -0.5, 0.1, 0.0 (a) and 0.0 (b)
    assert mm["n"] == 4 and abs(mm["mean_diff"] - (-0.5 + 0.1) / 4) < 1e-6 and mm["basis"] == "support_T0.7"
    assert mm["trivial_zero_frac"] == 0.25
    assert mm["nontrivial"]["n"] == 3 and abs(mm["nontrivial"]["mean_abs_diff"] - 0.1 / 3) < 1e-6
    sp = out["support"]                                 # trained targets: positions 0, 1, 2 of a, position 1 of b
    assert sp["n"] == 4 and sp["outside_frac"] == 0.5 and sp["support_size1_frac"] == 0.75
    assert sp["size_mean"] == 1.5 and sp["tie_overflow"] == 1 and sp["ent_s_mean"] == 2.0
    assert abs(sp["log_z_mean"] - (-(0 + 1 + 2) / 100 - 1 / 100) / 4) < 1e-6


def test_scorer_from_config_in_both_modes():
    from training.rl.logprob import Scorer
    pytest.importorskip("liger_kernel")
    f = Scorer.from_config(None, cfg())
    assert (f.support, f.top_k, f.top_p, f.softcap) == ("full", None, None, 30.0)
    s = Scorer.from_config(None, cfg(score_support="topk_topp"))
    assert (s.support, s.top_k, s.top_p) == ("topk_topp", 64, 0.95)


def test_flashinfer_sampler_is_refused_for_processed_logprobs(tmp_path, monkeypatch):
    from training.rl import rollout
    monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "1")
    with pytest.raises(ValueError, match="FLASHINFER"):
        rollout.hist_env(cfg(score_support="topk_topp"), tmp_path, tmp_path / "l", "x", train_rollout=True)
    rollout.hist_env(cfg(), tmp_path, tmp_path / "l", "x", train_rollout=True)            # full mode: allowed


def test_server_record_reads_only_this_start_and_both_flag_forms(tmp_path):
    from training.rl import rollout
    log = tmp_path / "serve.log"
    assert rollout.cmd_logprobs_mode("CMD x --logprobs-mode=processed_logprobs --y") == "processed_logprobs"
    assert rollout.cmd_logprobs_mode("CMD x --logprobs-mode 'processed_logprobs'") == "processed_logprobs"
    assert rollout.cmd_logprobs_mode("CMD x --max-num-seqs 8") == "raw_logprobs"
    log.write_text("CMD old run --max-num-seqs 8\nINFO ...\n")                 # an earlier run of the same name
    off = log.stat().st_size
    with open(log, "a") as fh:
        fh.write("CMD new --logprobs-mode=processed_logprobs\nINFO up\n")
    with pytest.raises(RuntimeError, match="different"):
        rollout.served_logprobs_mode(log)                                       # the whole log mixes both runs
    rec = rollout.write_server_record(tmp_path, log, off)
    assert rec["logprobs_mode"] == "processed_logprobs" and rec["cmd"].startswith("CMD new")
    assert json.loads((tmp_path / rollout.SERVER_RECORD).read_text())["offset"] == off
    assert rollout.write_server_record(tmp_path, tmp_path / "none.log", 0)["logprobs_mode"] is None


def fake_loop(c, msgs):
    return SimpleNamespace(cfg=c, log=msgs.append)


def test_batch_stamp_prefers_the_step_server_record(tmp_path, monkeypatch):
    from training.rl import config as C
    from training.rl import loop, rollout
    sup, full, msgs = cfg(score_support="topk_topp"), cfg(), []       # built before ROOT moves (they read sampling.yaml)
    monkeypatch.setattr(C, "ROOT", tmp_path)
    (tmp_path / "runs/logs").mkdir(parents=True)
    sd = tmp_path / "step"
    sd.mkdir()
    # no record, no log: the config, logged
    assert loop.Loop._logprobs_mode(fake_loop(sup, msgs), 0, sd) == "processed_logprobs" and "no server CMD" in msgs[0]
    # no record: the whole serve log (old steps)
    (tmp_path / "runs/logs/serve_rl_t_s0000.log").write_text("CMD a --max-num-seqs 8\n")
    with pytest.raises(RuntimeError, match="raw_logprobs"):
        loop.Loop._logprobs_mode(fake_loop(sup, []), 0, sd)
    assert loop.Loop._logprobs_mode(fake_loop(full, []), 0, sd) == "raw_logprobs"
    # a record wins over the (stale, appended) log
    (sd / rollout.SERVER_RECORD).write_text(json.dumps({"logprobs_mode": "processed_logprobs"}))
    assert loop.Loop._logprobs_mode(fake_loop(sup, []), 0, sd) == "processed_logprobs"
    with pytest.raises(RuntimeError, match="rollout_server.json"):                # disagreeing with the config
        loop.Loop._logprobs_mode(fake_loop(full, []), 0, sd)


def capture_calls(params_list):
    return [{"utc": f"t{i}", "status": 200, "params": prm, "prompt_ids": [i], "completion_ids": [1, 2],
             "completion_logprobs": [-0.1, -0.2]} for i, prm in enumerate(params_list)]


def test_calls_sampled_with_other_params_are_dropped_or_refused():
    from training.rl import rollouts
    want = {"temperature": 0.7, "top_k": 64, "top_p": 0.95}
    ok = {"temperature": 0.7, "top_k": 64.0, "top_p": 0.95}
    default = {"temperature": None, "top_k": None, "top_p": None}            # e.g. a call that sent no params
    assert rollouts.params_match(ok, want) and not rollouts.params_match(default, want)
    assert not rollouts.params_match({**ok, "top_p": 1.0}, want)
    row = {"run_id": "r", "id": "t", "resolved_kaggle": True, "settings": {"file_sha": {rollouts.ADAPTER_KEY: "s"}}}
    cap = {"r/t": capture_calls([ok, default, ok])}
    stats = {}
    ro, = rollouts.build([row], {k: list(v) for k, v in cap.items()}, "s", capture_stats=stats, sampling=want)
    assert len(ro.calls) == 2 and stats["sampling_mismatch_dropped"] == 1 and not ro.exclude
    with pytest.raises(ValueError, match="call 1"):
        rollouts.build([row], {k: list(v) for k, v in cap.items()}, "s", sampling=want, strict_sampling=True)
    ro, = rollouts.build([row], {k: list(v) for k, v in cap.items()}, "s")    # no check asked: unchanged
    assert len(ro.calls) == 3


def test_read_capture_keeps_each_calls_sampling_params(tmp_path):
    import gzip
    from training.rl import rollouts
    path = tmp_path / "c.jsonl.gz"
    with gzip.open(path, "wt") as fh:
        for i, req in enumerate([{"temperature": 0.7, "top_k": 64.0, "top_p": 0.95, "messages": []},
                                 {"messages": [{"role": "user", "content": "hi"}]}]):
            fh.write(json.dumps({"utc": f"t{i}", "rollout_id": "r/t", "status": 200, "request": req,
                                 "tito": {"prompt_ids": [i], "completion_ids": [1]}}) + "\n")
    cap, _ = rollouts.read_capture(path)
    assert [c["params"] for c in cap["r/t"]] == [{"temperature": 0.7, "top_k": 64.0, "top_p": 0.95},
                                                 {"temperature": None, "top_k": None, "top_p": None}]


def test_step_agent_sampling_must_match_the_trainers(tmp_path):
    import shutil
    from training.rl import config as C
    from training.rl import loop
    c = cfg(score_support="topk_topp")
    sd = tmp_path / "step"
    shutil.copytree(C.ROOT / c.base_agent / "configs", sd / "agent" / "configs")
    assert loop.Loop._check_agent_sampling(fake_loop(c, []), sd) == {"temperature": 0.7, "top_k": 64, "top_p": 0.95}
    f = sd / "agent/configs/sampling.yaml"
    f.write_text(f.read_text().replace("top_p: 0.95", "top_p: 1.0"))
    with pytest.raises(RuntimeError, match="other sampling params"):
        loop.Loop._check_agent_sampling(fake_loop(c, []), sd)


def test_training_rollouts_ask_for_the_processed_server(tmp_path, monkeypatch):
    """Both call sites that start a training-rollout server pass train_rollout=True (loop._rollout, the non-sampled
    path, through rollout.run to hist_env); sampler.run's is covered in test_sampler.py."""
    from training.rl import loop, rollout
    seen = []
    real = rollout.hist_env
    monkeypatch.setattr(rollout, "hist_env", lambda *a, **k: (seen.append(k.get("train_rollout")), real(*a, **k))[1])
    monkeypatch.setattr(rollout, "remove_leftover_sandboxes", lambda *a, **k: 0)
    c = cfg(score_support="topk_topp")
    rollout.run(c, tmp_path, "p", ["t"], 1, tmp_path / "ledger", tmp_path / "tasks", "x",
                runner=lambda *a, **k: None, attempts=1, train_rollout=True)
    assert seen == [True]
    got = {}

    def fake_run(*a, **k):
        got.update(k)
        return SimpleNamespace(run_ids=["p_p1"], capture=tmp_path / "c", expected=1, prefix="p")
    monkeypatch.setattr(rollout, "run", fake_run)
    monkeypatch.setattr(rollout, "check_train_only", lambda ids: None)
    monkeypatch.setattr(rollout, "ledger_count", lambda *a: 1)
    monkeypatch.setattr(loop.gpu, "wait_free", lambda *a, **k: None)
    fake = SimpleNamespace(cfg=c, ledger=tmp_path / "ledger", log=print, pool=lambda: ["t"], _stalls=lambda p: 0)
    fake._rollout_tasks = lambda *a, **k: loop.Loop._rollout_tasks(fake, *a, **k)
    assert c.sampling.groups == 0
    loop.Loop._rollout(fake, 0, tmp_path)
    assert got.get("train_rollout") is True
