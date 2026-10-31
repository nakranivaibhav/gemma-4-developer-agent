"""KL to a frozen reference (algo.use_kl_loss) and PPO epochs > 1 with clipping, on CPU.
- losses.kl_segment_loss: per-segment pieces add up to the full-batch KL loss; "k3+" value = k3, gradient = k2's.
- train_batch: KL gradient = hand formula; 0 when policy == reference; it pulls the policy back toward the reference.
- PPO epochs: epoch 1 is unclipped (ratio 1), later epochs clip once the ratio leaves [0.8, 1.2].
- RefScorer on a tiny real PEFT model: load_adapter(is_trainable=False) must not leave the model in eval mode, the
  trainable set survives the adapter switch, "ref" / "base" give the right reference."""
import copy
from types import SimpleNamespace

import pytest
import torch

from training.rl import losses as L
from training.rl.batch import Batch
from training.rl.tests.test_train_core import NoStep, Tiny, algo, seg, toy_batch
from training.rl.train_step import RefScorer, train_batch


def kl_algo(**kw):
    return algo(**{"use_kl_loss": True, "kl_coef": 0.5, "kl_type": "k3+", **kw})


def ref_of(model):
    frozen = copy.deepcopy(model)

    def ref(segments, T):
        with torch.no_grad():
            return [frozen.score(s["ids"], s["mask"], T)[0] for s in segments]
    return ref


def nudge(model, eps=0.3, seed=5):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(eps * torch.randn(p.shape, generator=g))
    return model


def grads(model, batch, a, ref=None, T=0.7):
    params = list(model.parameters())
    out = train_batch(model.score, params, NoStep(params), batch, a, T, 1e9, log_mismatch=False, device="cpu",
                      ref=ref)
    return [p.grad.clone() for p in params], out


# ------------------------------------------------------------------ losses.kl_segment_loss
def test_kl_pieces_add_up_to_full_batch_and_grad_is_k2():
    from verl.trainer.ppo.core_algos import agg_loss, kl_penalty
    g = torch.Generator().manual_seed(0)
    spec = [(0, 6), (0, 4), (1, 5)]                       # try 0 in two segments
    lps = [(-torch.rand(n, generator=g, dtype=torch.float64) * 2).requires_grad_() for _, n in spec]
    refs = [lp.detach() + 0.3 * torch.randn(lp.shape, generator=g, dtype=torch.float64) for lp in lps]
    ms = [(torch.rand(n, generator=g) > 0.3).double() for _, n in spec]
    C, B = 64.0, 2
    cfg = L.make_config(SimpleNamespace(policy_loss="vanilla", loss_agg_mode="seq-mean-token-sum-norm",
                                        loss_scale_factor=C, clip_ratio_low=0.2, clip_ratio_high=0.2,
                                        clip_ratio_c=3.0), B, 999)
    total = 0.0
    for lp, r, m in zip(lps, refs, ms):
        loss, _ = L.kl_segment_loss(lp, r, m, cfg)
        loss.backward()
        total += loss.item()
    rows = [torch.cat(lps[:2]).detach(), lps[2].detach()]
    rrows, mrows = [torch.cat(refs[:2]), refs[2]], [torch.cat(ms[:2]), ms[2]]
    T = max(len(x) for x in rows)
    pad = lambda x: torch.nn.functional.pad(x, (0, T - len(x)))
    full = agg_loss(kl_penalty(torch.stack([pad(x) for x in rows]), torch.stack([pad(x) for x in rrows]), "k3"),
                    torch.stack([pad(x) for x in mrows]), "seq-mean-token-sum-norm", global_batch_size=B,
                    loss_scale_factor=C)
    assert total == pytest.approx(full.item(), abs=1e-12)
    for lp, r, m in zip(lps, refs, ms):
        assert torch.allclose(lp.grad, (lp.detach() - r) * m / (C * B))


def test_kl_is_zero_when_policy_equals_reference_and_reference_gets_no_grad():
    lp = torch.tensor([-0.5, -1.0, -2.0], requires_grad=True)
    ref = lp.detach().clone().requires_grad_()
    cfg = L.make_config(SimpleNamespace(policy_loss="vanilla", loss_agg_mode="seq-mean-token-sum-norm",
                                        loss_scale_factor=4.0, clip_ratio_low=0.2, clip_ratio_high=0.2,
                                        clip_ratio_c=3.0), 1, 3)
    loss, kl = L.kl_segment_loss(lp, ref, torch.ones(3), cfg)
    loss.backward()
    assert loss.item() == 0.0 and kl == 0.0 and torch.all(lp.grad == 0) and ref.grad is None
    with pytest.raises(ValueError):
        L.kl_segment_loss(lp, ref, torch.ones(3), cfg, "full")


# ------------------------------------------------------------------ train_batch with KL
def test_kl_off_is_unchanged_and_kl_at_reference_adds_nothing():
    m = Tiny()
    g_plain, _ = grads(m, toy_batch(), algo())
    g_kl, out = grads(m, toy_batch(), kl_algo(), ref=ref_of(m))       # reference == policy
    for a, b in zip(g_plain, g_kl):
        assert torch.allclose(a, b, atol=1e-7)
    assert out["epochs"][0]["kl"] == pytest.approx(0.0, abs=1e-9) and "ref_seconds" in out


def test_kl_gradient_matches_hand_formula():
    m = Tiny()
    ref_model = copy.deepcopy(m)
    nudge(m)
    b, coef, C, T = toy_batch(), 0.5, 16.0, 0.7
    g_kl, out = grads(m, b, kl_algo(kl_coef=coef), ref=ref_of(ref_model))
    m.zero_grad()
    loss, kl_sum, tok = 0.0, 0.0, 0
    for s in b.segments:
        lp, _ = m.score(s["ids"], s["mask"], T)
        with torch.no_grad():
            r, _ = ref_model.score(s["ids"], s["mask"], T)
        msk = torch.tensor(s["mask"][1:], dtype=torch.float32)
        d = (lp - r) * msk
        loss = loss - s["adv"] * lp.sum() / (C * b.n_tries) + coef * 0.5 * (d ** 2).sum() / (C * b.n_tries)
        kl_sum += ((torch.exp(r - lp) - (r - lp) - 1) * msk).sum().item()     # k3 value
        tok += sum(s["mask"])
    loss.backward()
    for a, h in zip(g_kl, [p.grad for p in m.parameters()]):
        assert torch.allclose(a, h, atol=1e-6)
    assert out["epochs"][0]["kl"] == pytest.approx(kl_sum / tok, rel=1e-5)


def test_kl_pulls_the_policy_back_to_the_reference():
    ref_model = Tiny()
    b = Batch("x", 1, 4, [seg("a", 1e-6, [1, 2, 3, 4, 5], [0, 0, 1, 1, 1])])     # ~no policy signal: KL only

    def kl_after(steps):
        m = nudge(copy.deepcopy(ref_model), eps=0.5)
        opt = torch.optim.SGD(m.parameters(), lr=2.0)
        out = None
        for _ in range(steps):
            out = train_batch(m.score, list(m.parameters()), opt, b, kl_algo(kl_coef=1.0), 0.7, 1e9,
                              log_mismatch=False, device="cpu", ref=ref_of(ref_model))
        return out["epochs"][0]["kl"]
    k1, k20 = kl_after(1), kl_after(20)
    assert k1 > 0 and k20 < 0.5 * k1


def test_kl_needs_a_reference():
    with pytest.raises(ValueError, match="reference"):
        grads(Tiny(), toy_batch(), kl_algo(), ref=None)


# ------------------------------------------------------------------ PPO epochs > 1: clipping
def test_ppo_epochs_clip_only_after_the_first_update():
    m = Tiny()
    opt = torch.optim.SGD(m.parameters(), lr=20.0)                  # big steps: ratios leave [0.8, 1.2]
    out = train_batch(m.score, list(m.parameters()), opt, toy_batch(), algo(ppo_epochs=4), 0.7, 1e9,
                      log_mismatch=False, device="cpu")
    clip = [e["actor/pg_clipfrac"] for e in out["epochs"]]
    assert clip[0] == 0.0 and out["epochs"][0]["actor/ppo_kl"] == 0.0     # epoch 1: on-policy, ratio exactly 1
    assert max(clip[1:]) > 0


def test_clipped_epoch_gradient_equals_hand_ppo():
    """Epoch 2 of train_batch == the hand PPO-clip loss with old = epoch-1 log-probs (dual clip off for A > 0)."""
    m = Tiny()
    b = Batch("x", 1, 4, [seg("a", 1.0, [1, 2, 3, 4, 5, 6], [0, 0, 1, 1, 1, 1])])
    s, T, C, eps = b.segments[0], 0.7, 16.0, 0.2
    with torch.no_grad():
        old, _ = m.score(s["ids"], s["mask"], T)
    seen = []

    class Rec(torch.optim.SGD):
        def step(self):
            seen.append([p.grad.clone() for p in m.parameters()])
            super().step()
    opt = Rec(m.parameters(), lr=20.0)
    m_copy = copy.deepcopy(m)
    train_batch(m.score, list(m.parameters()), opt, b, algo(ppo_epochs=2), T, 1e9, log_mismatch=False, device="cpu")
    with torch.no_grad():                                           # replay epoch 1's update on the copy
        for p, g in zip(m_copy.parameters(), seen[0]):
            p.sub_(20.0 * g)
    lp, _ = m_copy.score(s["ids"], s["mask"], T)
    msk = torch.tensor(s["mask"][1:], dtype=torch.float32)
    ratio = torch.exp(lp - old)
    per_tok = torch.maximum(-ratio, -torch.clamp(ratio, 1 - eps, 1 + eps)) * msk
    (per_tok.sum() / (C * 1)).backward()
    assert ((ratio > 1 + eps) & msk.bool()).any() or ((ratio < 1 - eps) & msk.bool()).any()  # the clip is exercised
    for a, h in zip(seen[1], [p.grad for p in m_copy.parameters()]):
        assert torch.allclose(a, h, atol=1e-6)


# ------------------------------------------------------------------ RefScorer on a real (tiny) PEFT model
class TinyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.emb = torch.nn.Embedding(40, 8)
        self.proj = torch.nn.Linear(8, 8)
        self.out = torch.nn.Linear(8, 40)

    def forward(self, ids):
        return self.out(torch.tanh(self.proj(self.emb(ids))))


@pytest.fixture
def peft_policy(tmp_path):
    from peft import LoraConfig, PeftModel, get_peft_model
    torch.manual_seed(1)
    start = get_peft_model(TinyLM(), LoraConfig(r=2, target_modules=["proj", "out"], init_lora_weights=False))
    start.save_pretrained(tmp_path / "start")
    model = PeftModel.from_pretrained(TinyLM(), str(tmp_path / "start"), is_trainable=True)
    model.train()

    def score(ids, mask, T):
        lg = model(torch.tensor(ids[:-1]))
        y = torch.tensor(ids[1:])
        return torch.log_softmax(lg / T, -1).gather(-1, y[:, None])[:, 0] * torch.tensor(mask[1:]).float(), None
    return model, score, tmp_path / "start"


SEGS = [{"ids": [1, 2, 3, 4, 5], "mask": [0, 0, 1, 1, 1]}, {"ids": [7, 8, 9], "mask": [0, 1, 1]}]


def test_ref_scorer_adapter_keeps_train_mode_and_trainable_set(peft_policy):
    model, score, start = peft_policy
    before = {n for n, p in model.named_parameters() if p.requires_grad}
    ref = RefScorer(model, score, start)
    assert model.training, "load_adapter(is_trainable=False) left the model in eval mode"
    assert {n for n, p in model.named_parameters() if p.requires_grad} == before
    r0 = ref(SEGS, 0.7)
    pol = [score(s["ids"], s["mask"], 0.7)[0] for s in SEGS]
    assert all(torch.equal(a, b.detach()) for a, b in zip(r0, pol))         # step 0: reference == policy
    assert {n for n, p in model.named_parameters() if p.requires_grad} == before and model.active_adapter == "default"
    with torch.no_grad():                                                   # train the policy a little
        for n, p in model.named_parameters():
            if ".default." in n:
                p.mul_(1.5)
    r1 = ref(SEGS, 0.7)
    assert all(torch.equal(a, b) for a, b in zip(r0, r1))                  # the reference did not move
    pol1 = [score(s["ids"], s["mask"], 0.7)[0] for s in SEGS]
    assert not torch.allclose(pol1[0], r1[0])
    assert all(not r.requires_grad for r in r1)


def test_ref_scorer_base_is_the_model_without_adapter(peft_policy):
    model, score, _ = peft_policy
    ref = RefScorer(model, score, None)
    bare = TinyLM()
    want = torch.log_softmax(bare(torch.tensor(SEGS[0]["ids"][:-1])) / 0.7, -1).gather(
        -1, torch.tensor(SEGS[0]["ids"][1:])[:, None])[:, 0] * torch.tensor(SEGS[0]["mask"][1:]).float()
    assert torch.allclose(ref(SEGS, 0.7)[0], want, atol=1e-6)
    assert model.training and model.active_adapter == "default"


def test_ref_scorer_reference_has_no_dropout(tmp_path):
    """Real adapters carry lora_dropout 0.05; the "ref" copy is loaded after load_policy zeroed the policy's dropout,
    and RefScorer puts the model back in train mode: its dropout must be off too, or the reference is random."""
    from peft import LoraConfig, PeftModel, get_peft_model
    torch.manual_seed(1)
    cfg = LoraConfig(r=2, target_modules=["proj", "out"], init_lora_weights=False, lora_dropout=0.5)
    get_peft_model(TinyLM(), cfg).save_pretrained(tmp_path / "start")
    model = PeftModel.from_pretrained(TinyLM(), str(tmp_path / "start"), is_trainable=True)
    for mod in model.modules():                                    # as load_policy does
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    model.train()

    def score(ids, mask, T):
        lg = model(torch.tensor(ids[:-1]))
        return torch.log_softmax(lg / T, -1).gather(-1, torch.tensor(ids[1:])[:, None])[:, 0], None
    ref = RefScorer(model, score, tmp_path / "start")
    runs = [ref(SEGS, 0.7)[0] for _ in range(5)]
    assert all(torch.equal(runs[0], r) for r in runs[1:])
    assert torch.equal(runs[0], score(SEGS[0]["ids"], SEGS[0]["mask"], 0.7)[0].detach())
