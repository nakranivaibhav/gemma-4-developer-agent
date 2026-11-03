"""Worker for test_dist.py: train_batch on a tiny CPU model, one process (plain python) or under torchrun with
trainer.strategy = argv[1] (ddp | fsdp). Writes the trained weights, the metrics and optim.pt to argv[2]."""
import json
import sys
from pathlib import Path

import torch

from training.rl.batch import Batch
from training.rl.dist import Dist
from training.rl.tests.test_train_core import algo, seg
from training.rl.train_step import train_batch

V, D = 40, 8


class Gemma4TextDecoderLayer(torch.nn.Module):     # the class name dist.FSDP_WRAP shards
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(D, D)

    def forward(self, x):
        return x + torch.tanh(self.lin(x))


class Inner(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([Gemma4TextDecoderLayer() for _ in range(2)])


class ToyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.emb = torch.nn.Embedding(V, D)
        self.model = Inner()
        self.out = torch.nn.Linear(D, V)
        self.emb.weight.requires_grad_(False)       # frozen, like the base weights

    def forward(self, ids):
        x = self.emb(ids)
        for layer in self.model.layers:
            x = layer(x)
        return self.out(x)


def batch():
    """7 trained segments of different lengths (odd: world 2 needs one filler pass) + one with advantage 0."""
    g = torch.Generator().manual_seed(1)
    segs = []
    for k, (n, adv) in enumerate([(9, 1.0), (5, 1.0), (12, -0.5), (7, -0.5), (6, 0.75), (11, -0.25), (4, 0.5),
                                  (8, 0.0)]):
        ids = torch.randint(0, V, (n,), generator=g).tolist()
        mask = [0, 0] + [int(x) for x in torch.randint(0, 2, (n - 2,), generator=g)]
        mask[-1] = 1
        segs.append(seg(f"r{k % 4}", adv, ids, mask))
    return Batch(policy_sha="x", n_tries=4, n_tokens=sum(sum(s["mask"]) for s in segs), segments=segs)


def force_fsdp_on_cpu():
    """Accelerate ignores the FSDP plugin on CPU (MULTI_CPU is not in AcceleratorState's FSDP branch): set the
    distributed type to FSDP by hand so the "fsdp" runs really use FSDP2 under gloo (QA 2026-11-01, section 3)."""
    from accelerate.utils import DistributedType

    make = Dist._make_accelerator

    def _make(self):
        acc = make(self)
        if self.strategy == "fsdp":
            acc.state.distributed_type = DistributedType.FSDP
            acc.state.fsdp_plugin = self.fsdp_plugin()
        return acc

    Dist._make_accelerator = _make


def main():
    strategy, out = sys.argv[1], Path(sys.argv[2])
    if not torch.cuda.is_available():
        force_fsdp_on_cpu()
    dist = Dist(strategy)
    model = ToyLM()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.0)
    model, opt = dist.prepare(model, opt)
    params = [p for p in model.parameters() if p.requires_grad]

    def score(ids, mask, temperature, raw=False):
        lg = model(torch.tensor([ids[:-1]]))[0]
        y = torch.tensor(ids[1:])
        m = torch.tensor(mask[1:], dtype=torch.float32)
        lp = torch.log_softmax(lg / temperature, -1).gather(-1, y[:, None])[:, 0] * m
        r = None
        if raw:
            with torch.no_grad():
                r = torch.log_softmax(lg, -1).gather(-1, y[:, None])[:, 0] * m
        return lp, r

    metrics = train_batch(score, params, opt, batch(), algo(ppo_epochs=2), 1.0, 1.0, log_mismatch=True,
                          device="cpu", dist=dist)
    weights = dist.trainable_full(model)
    out.mkdir(parents=True, exist_ok=True)
    dist.save_optim(model, opt, out / "optim.pt")
    dist.load_optim(model, opt, out / "optim.pt")      # round trip: must write the same file again
    dist.save_optim(model, opt, out / "optim2.pt")
    if dist.main:
        if strategy == "fsdp":
            from torch.distributed.fsdp import FSDPModule

            metrics["fsdp_modules"] = sum(isinstance(m, FSDPModule) for m in model.modules())
        torch.save(weights, out / "weights.pt")
        (out / "metrics.json").write_text(json.dumps(metrics))
    dist.end()


if __name__ == "__main__":
    main()
