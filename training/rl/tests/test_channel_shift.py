"""model.channel_shift end to end on CPU: capture -> segments -> batch (json round trip) -> train_step.train_batch.

The model wrote ".<channel|>" (no newline); the next prompt shows ".\\n<channel|>". With newline_version template the
segment holds the shown newline (untrained) so later calls see their prompt exactly; channel_shift reads that
<channel|> target from the position before the newline, the context vLLM sampled it in. The reference is the exact
rule (a new segment at every history change: each call scored on its own prompt), which is what the shift must
reproduce. Tiny's logits at position j depend on ids[j] only, so every target's log-prob depends only on the token it
is predicted from: equal predicting tokens <=> equal log-probs, and any off-by-one shows up as a different gradient.
"""
import gzip
import json
from types import SimpleNamespace

import pytest
import torch

from training.rl import batch as B, rollouts as R, segments as S
from training.rl.dist import Dist
from training.rl.tests.conftest import CH, NEWLINES, NL1, NL2, call, ledger_row
from training.rl.tests.test_rollouts_batch import SYS, algo as batch_algo
from training.rl.train_step import RefScorer, read_batch, score_kw, train_batch

V = 120


class Tiny(torch.nn.Module):
    """Same contract as logprob.Scorer, back included: target ids[i] is predicted from position i - 1 - back[i]."""

    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.emb = torch.nn.Embedding(V, 6)
        self.out = torch.nn.Linear(6, V)

    def forward(self, ids):
        return self.out(self.emb(ids))

    def score(self, ids, mask, temperature, raw=False, back=None):
        self.seen.append(back)
        n = len(ids) - 1
        src = torch.arange(n) - (torch.tensor(back[1:]) if back is not None else 0)
        assert int(src.min()) >= 0
        lg = self(torch.tensor(ids)[src])
        y = torch.tensor(ids[1:])
        m = torch.tensor(mask[1:], dtype=torch.float32)
        lp = torch.log_softmax(lg / temperature, -1).gather(-1, y[:, None])[:, 0] * m
        r = None
        if raw:
            with torch.no_grad():
                r = torch.log_softmax(lg, -1).gather(-1, y[:, None])[:, 0] * m
        return lp, r

    seen: list


def tiny(seed=0):
    t = Tiny(seed)
    t.seen = []
    return t


def train_algo(**kw):
    d = dict(policy_loss="vanilla", loss_agg_mode="seq-mean-token-sum-norm", loss_scale_factor=16.0,
             clip_ratio_low=0.2, clip_ratio_high=0.2, clip_ratio_c=3.0, ppo_epochs=1)
    d.update(kw)
    return SimpleNamespace(**d)


class NoStep:
    def __init__(self, params):
        self.params = params

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None

    def step(self):
        pass


def tries(no_newline=True, n_calls=3):
    """Two tries of one task (one solved), each n_calls calls; the model writes no newline before <channel|> (or one
    newline, which the template merges into NL2), the template shows one more."""
    rows, cap = [], {}
    for i, solved in enumerate([True, False]):
        run, hist, calls = f"p{i}", list(SYS), []
        for k in range(n_calls):
            text = [10 + i + 3 * k, 70 + 10 * i + k]     # the token before <channel|> differs per try: the two
                                                        # tries' advantages (+1, -1) must not cancel its gradient
            g = text + ([CH] if no_newline else [NL1, CH]) + [30 + k, 50 + i]
            calls.append(call(hist, g))
            hist = hist + text + ([NL1] if no_newline else [NL2]) + [CH, 30 + k, 50 + i] + [60 + k]
        rows.append(ledger_row(run, "t", solved))
        cap[f"{run}/t"] = calls
    return R.build(rows, cap, "aaaa")


def make(ro, rules):
    return B.make(ro, batch_algo(), 10_000, "aaaa", NEWLINES, CH, newline_runs=rules is not None, rules=rules)


SHIFT = S.JoinRules(newline_template=True, channel_shift=True)
TEMPLATE = S.JoinRules(newline_template=True)


def grads(batch, seed=0, **kw):
    m = tiny(seed)
    params = list(m.parameters())
    out = train_batch(m.score, params, NoStep(params), batch, train_algo(**kw), 0.7, 1e9, log_mismatch=True,
                      device="cpu")
    return [p.grad.clone() for p in params], out, m


def test_batch_carries_back_on_exactly_the_shifted_channel_targets_and_survives_json(tmp_path):
    b = make(tries(), SHIFT)
    assert len(b.segments) == 2                                   # one segment per try (joined)
    for s in b.segments:
        xs = [x for x, t in enumerate(s["ids"]) if t == CH and s["mask"][x]]
        # calls 1-2: re-rendered with a newline by the next prompt -> shifted by 1; the last call is never
        # re-rendered, so its <channel|> already sits in vLLM's context and is not shifted
        assert [s["back"][x] for x in xs] == [1, 1, 0]
        assert all(s["ids"][x - 1] == NL1 and not s["mask"][x - 1] for x in xs[:2])
        assert s["ids"][xs[2] - 1] != NL1 and s["mask"][xs[2] - 1]
        assert sum(1 for v in s["back"] if v) == 2
    p = tmp_path / "batch.json.gz"
    with gzip.open(p, "wt") as fh:
        json.dump(b.to_dict(), fh)
    assert read_batch(p).segments == b.segments
    assert all("back" not in s for s in make(tries(), TEMPLATE).segments)   # off: the batch is as before


def test_shift_trains_exactly_like_the_exact_rule_and_template_alone_does_not():
    exact = make(tries(), None)            # a new segment per call: every target in vLLM's own context
    shift = make(tries(), SHIFT)
    templ = make(tries(), TEMPLATE)
    assert len(exact.segments) > len(shift.segments) == len(templ.segments)
    ge, oe, _ = grads(exact)
    gs, os_, _ = grads(shift)
    gt, _, _ = grads(templ)
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(ge, gs))
    assert not all(torch.allclose(a, b, atol=1e-6) for a, b in zip(ge, gt))
    assert oe["epochs"][0]["loss"] == pytest.approx(os_["epochs"][0]["loss"], abs=1e-6)
    assert oe["mismatch"]["n"] == os_["mismatch"]["n"]            # same targets compared with vLLM
    assert oe["mismatch"]["mean_diff"] == pytest.approx(os_["mismatch"]["mean_diff"], abs=1e-6)
    assert oe["mismatch"]["mean_abs_diff"] == pytest.approx(os_["mismatch"]["mean_abs_diff"], abs=1e-6)


def test_shift_matches_exact_over_ppo_epochs_with_clipping():
    """Epoch 2 reuses epoch 1's log-probs as old: they must have been taken with the shift too."""
    ge, oe, _ = grads(make(tries(), None), ppo_epochs=3)
    gs, os_, _ = grads(make(tries(), SHIFT), ppo_epochs=3)
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(ge, gs))
    for a, b in zip(oe["epochs"], os_["epochs"]):
        assert a["loss"] == pytest.approx(b["loss"], abs=1e-6)


def test_a_sampled_newline_of_another_length_is_left_as_template():
    b = make(tries(no_newline=False), SHIFT)
    assert all("back" not in s for s in b.segments)
    gs, _, _ = grads(b)
    gt, _, _ = grads(make(tries(no_newline=False), TEMPLATE))
    assert all(torch.equal(a, c) for a, c in zip(gs, gt))


def test_every_pass_gets_back_policy_and_mismatch():
    b = make(tries(), SHIFT)
    _, _, m = grads(b)
    assert len(m.seen) == 2 and all(v == s["back"] for v, s in zip(m.seen, b.segments))


class TwoRanks(Dist):
    """Rank 1 of 2, collectives as pass-throughs: rank 1 gets a filler pass when there is one segment."""

    def __init__(self):
        super().__init__()
        self.world, self.rank = 2, 1

    def finish_grads(self, params):
        pass

    def sum_floats(self, values):
        return values

    def sum_dict(self, d):
        return d

    def cat_cpu(self, tensors):
        return tensors


def test_filler_pass_gets_back():
    b = make(tries(), SHIFT)
    b.segments = b.segments[:1]
    m = tiny()
    params = list(m.parameters())
    train_batch(m.score, params, NoStep(params), b, train_algo(), 0.7, 1e9, log_mismatch=False, device="cpu",
                dist=TwoRanks())
    assert m.seen == [b.segments[0]["back"]]                     # the filler pass, with the segment's back


def test_reference_pass_gets_back():
    b = make(tries(), SHIFT)
    seen = []

    class Bare(torch.nn.Module):          # RefScorer with adapter_dir=None needs disable_adapter + active_adapter
        active_adapter = "default"

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def disable_adapter(self):
            import contextlib
            return contextlib.nullcontext()

    model = Bare()
    model.train()

    def score(ids, mask, T, back=None):
        seen.append(back)
        return torch.zeros(len(ids) - 1), None

    RefScorer(model, score, None)(b.segments, 0.7)
    assert seen == [s["back"] for s in b.segments]


def test_a_scorer_without_back_fails_loudly_on_a_shifted_batch():
    b = make(tries(), SHIFT)

    def old_score(ids, mask, temperature, raw=False):
        return torch.zeros(len(ids) - 1, requires_grad=True), None

    with pytest.raises(TypeError, match="back"):
        train_batch(old_score, [], NoStep([]), b, train_algo(), 0.7, 1e9, log_mismatch=False, device="cpu")


def test_score_kw_is_empty_without_back():
    assert score_kw({"ids": [1, 2], "mask": [0, 1]}) == {}
    assert score_kw({"back": [0, 0]}) == {}
    assert score_kw({"back": [0, 1]}) == {"back": [0, 1]}
