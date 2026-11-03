"""Multi-GPU training for train_step, through Accelerate: one process per GPU, launched by torchrun (loop.py).

trainer.strategy (config.py):
- "ddp": every GPU holds the whole model; LoRA gradients are all-reduced once per epoch (E2B, E4B).
- "fsdp": FSDP2 shards each decoder layer across the GPUs; the tied embedding + final norm form one group and the
  rest (per-layer embeddings) the root group (Accelerate's layout). The vision and audio towers are dropped first
  (gemma_lora.fsdp_ready: text-only training never calls them, and fully_shard on Gemma4VisionModel failed:
  "Some parameters are not in the module tree", 2026-11-01). For models whose full bf16 weights do not fit one GPU
  (12B, 31B). Every rank loads the base on CPU first, so CPU RAM must hold one copy per GPU (31B: 4 x 62 GB;
  rank-0-only loading is not wired yet).

Order: every rank loads the model BEFORE the process group exists (the Accelerator is made in prepare). With a
process group alive, compressed-tensors decompresses through its multi-rank path (replace_module_parallel +
distributed caches), which nothing here has tested (QA 2026-11-01, docs/qa_trainer_multigpu_2026-11-01.md 1b).
After wrapping, a cross-rank checksum of the buffers (and, under DDP, of every parameter) must agree.

What both share, and why:
- The batch's segments are dealt across ranks by length (schedule): sorted longest first, cut into rounds of
  `world` segments, rank r takes the r-th of each round. Every rank runs the same number of forward/backward
  passes (FSDP gathers each layer's weights in lockstep, so the counts must match); a rank short of one in the last
  round runs a filler pass on the shortest segment with its loss times 0.
- The loss is already normalised by the step's global counts (losses.make_config), so the right gradient is the SUM
  over ranks. DDP and FSDP both AVERAGE, so the fp32 LoRA gradients are multiplied by `world` after the last pass
  (finish_grads; scaling the loss instead would change the bf16 backward's rounding unless world is a power of 2).
- DDP runs with broadcast_buffers=False: the default re-sends all 984 buffers (rotary tables, tower observers) from
  rank 0 at every synced forward; none of them changes, and over gloo the copy corrupted rank 1's rotary tables
  (QA 2026-11-01, section 1).
- Gradients sync only on each rank's last pass of an epoch (no_sync before it): one all-reduce / reduce-scatter per
  epoch instead of one per segment.
- With one process (no torchrun) Dist is a no-op: train_step runs exactly as before, segments in batch order.

The adapter and the optimizer state are written by rank 0 in the single-GPU formats (adapter_model.safetensors,
optim.pt with integer parameter keys), so a run can change its GPU count or strategy between steps.
"""
from __future__ import annotations

import contextlib
import os

import torch

STRATEGIES = ("ddp", "fsdp")
FSDP_WRAP = ["Gemma4TextDecoderLayer"]


def launched() -> bool:
    """True under torchrun (WORLD_SIZE is set), even with one process."""
    return "WORLD_SIZE" in os.environ


def schedule(lengths: list[int], world: int, rank: int) -> list[int | None]:
    """Indices into `lengths` this rank processes, in order; None = a filler pass. Same length on every rank.
    world 1: every index in its original order."""
    if world == 1:
        return list(range(len(lengths)))
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    rounds = -(-len(order) // world)
    mine = []
    for r in range(rounds):
        j = r * world + rank
        mine.append(order[j] if j < len(order) else None)
    return mine


class Dist:
    """Single process: every method is a pass-through. Under torchrun: an Accelerator with DDP or FSDP2."""

    def __init__(self, strategy: str | None = None):
        """No process group yet (see Order above): only the torchrun environment is read."""
        self.acc, self.model = None, None
        self.world, self.rank, self.local, self.strategy = 1, 0, 0, None
        if not launched():
            return
        if strategy not in STRATEGIES:
            raise ValueError(f"trainer.strategy: one of {STRATEGIES}, not {strategy!r}")
        self.strategy = strategy
        self.world, self.rank = int(os.environ["WORLD_SIZE"]), int(os.environ["RANK"])
        self.local = int(os.environ.get("LOCAL_RANK", 0))
        if torch.cuda.is_available():
            torch.cuda.set_device(self.local)        # "cuda" in the model code = this rank's GPU

    @staticmethod
    def fsdp_plugin():
        from accelerate import FullyShardedDataParallelPlugin

        return FullyShardedDataParallelPlugin(
            fsdp_version=2, auto_wrap_policy="transformer_based_wrap", transformer_cls_names_to_wrap=FSDP_WRAP,
            reshard_after_forward=True, state_dict_type="FULL_STATE_DICT", cpu_ram_efficient_loading=False)

    def _make_accelerator(self):
        from accelerate import Accelerator
        from accelerate.utils import DistributedDataParallelKwargs

        plugin = self.fsdp_plugin() if self.strategy == "fsdp" else None
        # mixed_precision "no": the weights are already bf16 (base) / fp32 (LoRA), as on one GPU. cpu: the CPU tests
        return Accelerator(mixed_precision="no", fsdp_plugin=plugin, cpu=not torch.cuda.is_available(),
                           kwargs_handlers=[DistributedDataParallelKwargs(broadcast_buffers=False)])

    @property
    def main(self) -> bool:
        return self.rank == 0

    @property
    def load_device(self) -> str:
        """Where load_base puts the weights: CPU under FSDP (fully_shard moves each rank's shard to its GPU)."""
        if self.strategy == "fsdp":
            return "cpu"
        return f"cuda:{self.local}" if launched() else "cuda"

    def prepare(self, model, opt):
        """-> (model to call forward on, optimizer). Single process: unchanged. Under torchrun: the process group
        starts here (after the model load), then DDP / FSDP2 wrapping and the cross-rank checksum."""
        if not launched():
            return model, opt
        self.acc = self._make_accelerator()
        if (self.acc.num_processes, self.acc.process_index) != (self.world, self.rank):
            raise RuntimeError(f"accelerate sees process {self.acc.process_index}/{self.acc.num_processes}, "
                               f"torchrun {self.rank}/{self.world}")
        if self.strategy == "fsdp" and not self.acc.is_fsdp2:
            raise RuntimeError(f"trainer.strategy fsdp, but Accelerate runs {self.acc.distributed_type}")
        if self.strategy == "fsdp":
            from training import gemma_lora

            gemma_lora.fsdp_ready(model)
        self.check_same(model, params=True)     # each rank's own load, before DDP's broadcast / FSDP's sharding
        model, opt = self.acc.prepare(model, opt)
        self.model = model
        self.check_same(model, params=False)    # buffers after wrapping (FSDP parameters are shards from here)
        return model, opt

    def check_same(self, model, params: bool):
        """Raise unless every rank holds the same floating-point buffers (and parameters)."""
        inner = self.unwrap(model) if self.model is not None else model
        ts = [b for _, b in sorted(inner.named_buffers()) if b.is_floating_point()]
        if params:
            ts += [p for _, p in sorted(inner.named_parameters())]
        sums = [t.detach().double().sum().to(self.acc.device) for t in ts]
        local = torch.stack(sums) if sums else torch.zeros(1, device=self.acc.device, dtype=torch.float64)
        parts = [torch.empty_like(local) for _ in range(self.world)]
        torch.distributed.all_gather(parts, local)
        bad = [r for r in range(1, self.world) if not torch.equal(parts[r], parts[0])]
        if bad:
            raise RuntimeError(f"ranks {bad} hold different weights/buffers than rank 0 after prepare")

    def finish_grads(self, params):
        """After an epoch's last pass: turn the cross-rank AVERAGE into the SUM; every trainable parameter must have a
        gradient (an unused one is silently never all-reduced under DDP)."""
        if self.world == 1:
            return
        missing = sum(1 for p in params if p.grad is None)
        if missing:
            raise RuntimeError(f"{missing} trainable parameters got no gradient this epoch")
        with torch.no_grad():
            for p in params:
                p.grad.mul_(self.world)

    def end(self):
        if self.acc is not None:
            self.acc.wait_for_everyone()
            torch.distributed.destroy_process_group()

    def unwrap(self, model):
        return self.acc.unwrap_model(model) if self.acc else model

    def sync(self, last: bool):
        """Context for one backward: gradients sync across ranks only when last is True."""
        if self.acc is None or last:
            return contextlib.nullcontext()
        return self.acc.no_sync(self.model)

    def sum_floats(self, values: list[float]) -> list[float]:
        if self.acc is None:
            return values
        t = torch.tensor(values, dtype=torch.float64, device=self.acc.device)
        torch.distributed.all_reduce(t)
        return t.tolist()

    def sum_dict(self, d: dict[str, float]) -> dict[str, float]:
        """Sum per key across ranks (a rank may lack keys: one with only filler passes has none)."""
        if self.acc is None:
            return d
        parts = [None] * self.world
        torch.distributed.all_gather_object(parts, d)
        out: dict[str, float] = {}
        for p in parts:
            for k, v in p.items():
                out[k] = out.get(k, 0.0) + v
        return out

    def max_float(self, x: float) -> float:
        if self.acc is None:
            return x
        t = torch.tensor([x], dtype=torch.float64, device=self.acc.device)
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
        return t.item()

    def cat_cpu(self, tensors: list[torch.Tensor]) -> list[torch.Tensor]:
        """Every rank's CPU tensors, on every rank (the log-prob mismatch metric)."""
        if self.acc is None:
            return tensors
        parts = [None] * self.world
        torch.distributed.all_gather_object(parts, tensors)
        return [t for p in parts for t in p]

    def clip(self, params, max_norm: float) -> float:
        if self.acc is None:
            return torch.nn.utils.clip_grad_norm_(params, max_norm).item()
        gn = self.acc.clip_grad_norm_(params, max_norm)
        return _full(gn).item()

    def trainable_full(self, model) -> dict[str, torch.Tensor]:
        """name -> full tensor (CPU) of every trainable parameter; a collective under FSDP (all ranks call it)."""
        inner = self.unwrap(model)
        return {n: _full(p.detach()).cpu() for n, p in inner.named_parameters() if p.requires_grad}

    def save_adapter(self, model, out):
        """Rank 0 writes the adapter exactly as model.save_pretrained does on one GPU."""
        inner = self.unwrap(model)
        if self.acc is None:
            inner.save_pretrained(out, selected_adapters=["default"])
            return
        sd = self.trainable_full(model) if self.strategy == "fsdp" else None
        if self.main:
            kw = {"state_dict": sd} if sd is not None else {}
            inner.save_pretrained(out, selected_adapters=["default"], **kw)
        self.acc.wait_for_everyone()

    def _names(self, model) -> list[str]:
        return [n for n, p in self.unwrap(model).named_parameters() if p.requires_grad]

    def save_optim(self, model, opt, path):
        """optim.pt in the single-GPU format (integer keys in the order of the trainable parameters)."""
        if self.acc is None:
            torch.save(opt.state_dict(), path)
            return
        if self.strategy == "ddp":
            if self.main:
                torch.save(_inner_opt(opt).state_dict(), path)
            self.acc.wait_for_everyone()
            return
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_optimizer_state_dict

        full = get_optimizer_state_dict(self.unwrap(model), _inner_opt(opt),
                                        options=StateDictOptions(full_state_dict=True, cpu_offload=True))
        if self.main:
            torch.save(fqn_to_index(full, self._names(model)), path)
        self.acc.wait_for_everyone()

    def load_optim(self, model, opt, path):
        dev = "cpu" if self.strategy == "fsdp" else _inner_opt(opt).param_groups[0]["params"][0].device
        sd = torch.load(path, map_location=dev)
        if self.acc is None:
            opt.load_state_dict(sd)
            return
        if self.strategy == "ddp":
            _inner_opt(opt).load_state_dict(sd)
            return
        from torch.distributed.checkpoint.state_dict import StateDictOptions, set_optimizer_state_dict

        set_optimizer_state_dict(self.unwrap(model), _inner_opt(opt), index_to_fqn(sd, self._names(model)),
                                 options=StateDictOptions(full_state_dict=True))


def _full(t):
    from torch.distributed.tensor import DTensor

    return t.full_tensor() if isinstance(t, DTensor) else t


def _inner_opt(opt):
    return getattr(opt, "optimizer", opt)          # accelerate's AcceleratedOptimizer wraps the torch one


def fqn_to_index(full: dict, names: list[str]) -> dict:
    """torch.distributed.checkpoint's name-keyed optimizer state -> torch's integer-keyed one (single GPU)."""
    pos = {n: i for i, n in enumerate(names)}
    if set(full["state"]) - set(pos):
        raise KeyError(f"optimizer state for unknown parameters: {sorted(set(full['state']) - set(pos))[:3]}")
    groups = [{**g, "params": [pos[n] for n in g["params"]]} for g in full["param_groups"]]
    return {"state": {pos[n]: v for n, v in full["state"].items()}, "param_groups": groups}


def index_to_fqn(sd: dict, names: list[str]) -> dict:
    if len({i for g in sd["param_groups"] for i in g["params"]}) != len(names):
        raise ValueError(f"optim state has {sum(len(g['params']) for g in sd['param_groups'])} parameters, "
                         f"the model {len(names)} trainable ones")
    groups = [{**g, "params": [names[i] for i in g["params"]]} for g in sd["param_groups"]]
    return {"state": {names[i]: v for i, v in sd["state"].items()}, "param_groups": groups}
