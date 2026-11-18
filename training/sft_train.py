"""LoRA SFT on a Gemma 4 int4 (compressed-tensors) checkpoint, from packed sequences.

usage:
  uv run training/sft_train.py --config training/configs/sft_e2b_v1.yaml
  uv run training/sft_train.py --config ... --max-steps 2 --no-wandb      # smoke test
  uv run training/sft_train.py --config ... --set train.lr=5e-5 run_name=foo

Input: packed.jsonl from training/sft_data.py, one row per sequence: {"text", "spans": [[a, b], ...]}.
Loss is on tokens [a, b) of each span only (the model's own thought + call + stop token).
Optional "weights": [w, ...], one per span (training/sft_self.py --weight per_task: each task counts once however many
passing tries it has). The loss is then the weighted mean over the sequence's loss tokens, sum(w_t * ce_t) / n_tokens;
a sequence is one try, so its spans share one weight and that is exactly w * (the unweighted mean): `weighted()`
multiplies the fused CE's mean by it (w = 1.0 gives the identical float; a file without "weights" adds no key and
runs the unchanged path). Spans of one sequence with different weights are refused. A file with any weights gives
every row a weight (1.0 when it has none, e.g. a mixed-in unweighted set). The val loss is weighted the same way.

What is non-standard, and why:
- Base weights: the int4 checkpoint is unpacked to bf16 on load (run_compressed=False). These are the
  exact values the scorer's int4 kernel computes with, so the adapter trains against the served base.
  Ship the adapter separately; never merge it into the int4 weights.
- Attention: E2B's global layers have head_dim 512 and 1 KV head. With GQA on, SDPA has no fused
  kernel for that and falls back to "math", which builds a 31 GB score matrix at 32k. We turn GQA off
  (transformers repeats the KV head) and force the memory-efficient SDPA kernel. Flex attention does
  not compile on the 5090 (needs 200 KB shared memory per block, card has 101 KB).
- Loss: the 262k vocab makes full logits ~34 GB at 32k, so liger's fused linear cross-entropy
  computes it in chunks from the final hidden state (checked: 0.7685 vs the model's own 0.7691).
- Trainer.model_accepts_loss_kwargs = False: our loss is a per-sequence mean, so the Trainer must
  divide by grad_accum itself; otherwise gradients are grad_accum x too large.
Peak memory on the longest sequence (32,748 tokens): 30.0 GB of 31.3 GB.

Validation loss (optional): config `val_data: <packed.jsonl>` (e.g. a builder's <out>/val.jsonl from --val-tasks) and
`val_every: 7` (optimizer steps; default 7). Every val_every steps and once at the end, ValLoss runs the trainer's own
compute_loss (same fused CE, softcap, spans) on every val sequence: batch 1, model.eval() (no LoRA dropout),
torch.no_grad() (no activations kept), inside the same compute_loss_context_manager; nothing it does touches the
optimizer, the RNG or the train data order. Logged as a stdout line `VAL step=14 val_loss=0.8120 seq_mean=... tokens=...
sequences=... peak_gb=...`, to wandb (trainer.log: val_loss, val_seq_mean), and to <output_dir>/run_meta.json `val`.
val_loss = loss-token-weighted mean over the whole val set; seq_mean = the mean of per-sequence means (the train loss's
form). Without val_data no callback is added: the training path is the one above, unchanged.

Several GPUs (2026-11-17, DDP): `envs/sft/bin/torchrun --nproc_per_node 4 training/sft_train.py --config ...
--set train.grad_accum=4`. One process per GPU, each with the whole model; the Trainer (Accelerate) wraps it in
DistributedDataParallel and deals the sequences round-robin to the ranks. An optimizer step then averages over
world x grad_accum sequences, so divide train.grad_accum by the GPU count to keep the single-GPU batch (16 = 4 x 4).
What the script does for it: each rank loads onto its own GPU; the seed is set BEFORE the LoRA is created so every
rank starts from the same adapter (DDP syncs gradients, never weights; a `LORA rank=.. checksum=..` line per rank
shows it); validation, run_meta.json and the final adapter are written by rank 0 only (the other ranks wait at
their next gradient sync during a val pass). A plain `python` launch (WORLD_SIZE unset) runs the unchanged
single-GPU path, seed set where it always was.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # before torch import

import argparse
import json
import subprocess
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
RANK = int(os.environ.get("LOCAL_RANK", "0"))        # set by torchrun: one process per GPU (module docstring: DDP)
WORLD = int(os.environ.get("WORLD_SIZE", "1"))


# ----------------------------------------------------------------------------- config
def load_config(path: Path, overrides: list[str]) -> dict:
    cfg = yaml.safe_load(open(path))
    for kv in overrides:                       # dotted key=value, value parsed as YAML
        key, val = kv.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    return cfg


# ----------------------------------------------------------------------------- data
class PackedDataset(torch.utils.data.Dataset):
    def __init__(self, path: Path, tok):
        self.rows = []
        for line in open(path):
            s = json.loads(line)
            ids = tok(s["text"], add_special_tokens=False)["input_ids"]
            assert len(ids) == s.get("n_tokens", s["spans"][-1][1]), "packed text does not match this tokenizer"
            labels = [-100] * len(ids)
            for a, b in s["spans"]:
                labels[a:b] = ids[a:b]
            row = {"input_ids": ids, "labels": labels}
            if s.get("weights") is not None:          # see module docstring: optional loss weights
                ws = [float(w) for w in s["weights"]]
                assert len(ws) == len(s["spans"]), "one weight per span"
                if len(set(ws)) > 1:
                    raise ValueError("spans of one sequence with different weights: not supported (one weight per "
                                     "sequence = per try)")
                row["loss_weight"] = ws[0]
            self.rows.append(row)
        if any("loss_weight" in r for r in self.rows):
            for r in self.rows:
                r.setdefault("loss_weight", 1.0)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]

    def summary(self) -> str:
        n_tok = sum(len(r["input_ids"]) for r in self.rows)
        n_loss = sum(l != -100 for r in self.rows for l in r["labels"])
        longest = max(len(r["input_ids"]) for r in self.rows)
        w = [r["loss_weight"] for r in self.rows if "loss_weight" in r]
        return (f"{len(self.rows)} sequences | {n_tok} tokens | {n_loss} loss tokens | longest {longest}"
                + (f" | weights mean {sum(w) / len(w):.4f} min {min(w):.4f} max {max(w):.4f}" if w else ""))


def weighted(loss, inputs):
    """The sequence's loss weight applied (see module docstring); no "loss_weight" in inputs: loss unchanged."""
    w = inputs.get("loss_weight")
    if w is None:
        return loss
    assert w.numel() == 1, "loss_weight needs batch size 1 (one sequence per micro-batch)"
    return loss * w.reshape(()).to(loss.dtype)


# ----------------------------------------------------------------------------- model
def load_init_adapter(model, adapter_dir) -> int:
    """Start from a saved LoRA (config key init_adapter: a folder with adapter_model.safetensors) instead of the
    zero-B init, e.g. more epochs on top of a finished run. Every LoRA tensor of the model must be in the file and the
    file must hold nothing else: a different rank or module list stops the run. Returns the count of tensors loaded."""
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    saved = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"))
    want = get_peft_model_state_dict(model)
    assert set(saved) == set(want), (f"init_adapter {adapter_dir}: {len(set(want) - set(saved))} LoRA tensors missing, "
                                     f"{len(set(saved) - set(want))} not in the model")
    bad = [k for k in want if saved[k].shape != want[k].shape]
    assert not bad, f"init_adapter {adapter_dir}: shape differs for {len(bad)} tensors, e.g. {bad[0]}"
    set_peft_model_state_dict(model, saved)
    after = get_peft_model_state_dict(model)
    assert all(torch.equal(after[k].cpu(), saved[k].to(after[k].dtype)) for k in saved), "init_adapter: weights not set"
    print(f"INIT_ADAPTER {adapter_dir}: {len(saved)} tensors loaded", flush=True)
    return len(saved)


def load_model(cfg: dict):
    from peft import LoraConfig, get_peft_model

    from gemma_lora import load_base   # int4 -> bf16 base, attention fix, E4B offload (shared with training/rl)

    if WORLD > 1:
        from transformers import set_seed

        torch.cuda.set_device(RANK)                   # "cuda" below (the PLE offload's output device) = this rank's GPU
        set_seed(cfg["train"]["seed"])                # the same LoRA init on every rank
    if WORLD > 1:
        # Loaded with device_map "cuda:N", compressed-tensors dispatches the model: every module's _parameters is a
        # DeviceCache that puts a weight on the GPU at each access, .to() changes nothing, and the "CPU-offloaded"
        # per-layer table (5.6 GB) is copied to the GPU in every forward (2026-11-18, 4x 5090: peak 29-31 GB; one
        # GPU with "cuda": 22-23 GB). Undo the dispatch, then offload for real.
        from compressed_tensors.offload import remove_dispatch

        from gemma_lora import offload_frozen_parts

        model = load_base(ROOT / cfg["model_dir"], offload_ple=False, device=f"cuda:{RANK}",
                          attention=cfg.get("attention", "sdpa"))
        remove_dispatch(model)
        if cfg.get("offload_ple"):
            offload_frozen_parts(model)
    else:
        # config attention (default sdpa): sdpa_swa = sliding layers only compute the keys inside the window
        model = load_base(ROOT / cfg["model_dir"], offload_ple=bool(cfg.get("offload_ple")), device="cuda",
                          attention=cfg.get("attention", "sdpa"))

    lc = cfg["lora"]
    # lora.layers_from N (default 0): LoRA only on decoder layers N and above. Nothing below layer N needs a
    # gradient then, so the backward pass stops there. 2026-11-18, training/attn_parity.py against an fp32 CPU run:
    # in bf16 the gradient of layers 18-41 matches fp32 (cosine >= 0.996) on 13-15k-token sequences, the gradient of
    # layers 0-11 does not (cosine 0.3-0.9, any attention path).
    first = int(lc.get("layers_from", 0))
    targets = []
    for name, mod in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if "language_model" not in name or leaf not in lc["modules"]:
            continue
        if first and ".layers." in name and int(name.split(".layers.")[1].split(".")[0]) < first:
            continue
        if lc.get("skip_kv_shared") and leaf in ("k_proj", "v_proj"):
            attn = model.get_submodule(name.rsplit(".", 1)[0])
            if getattr(attn, "is_kv_shared_layer", False):
                continue
        targets.append(name)

    model = get_peft_model(model, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                                             target_modules=targets))
    if cfg.get("init_adapter"):
        load_init_adapter(model, ROOT / cfg["init_adapter"])
    if not first:                                 # with layers_from the input must NOT ask for a gradient (see above)
        model.enable_input_require_grads()
    model.print_trainable_parameters()
    print(f"LoRA on {len(targets)} modules | {torch.cuda.memory_allocated() / 1e9:.1f} GB")
    if WORLD > 1:
        chk = sum(float(p.detach().double().abs().sum()) for p in model.parameters() if p.requires_grad)
        print(f"LORA rank={RANK} of {WORLD} checksum={chk:.6f}", flush=True)
    return model


def make_trainer_cls(softcap: float, offload_activations: bool = False, token_scaling: bool = False):
    import contextlib

    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
    from transformers import Trainer

    from gemma_lora import attention_masks, final_hidden

    fused_ce = LigerFusedLinearCrossEntropyLoss(softcap=softcap)
    # DFT (train.token_scaling, 2026-11-09; Wu et al. 2025, arXiv 2508.05629): each loss token's CE times its own
    # detached probability, -sg(p) log p (Liger use_token_scaling, softcap applied as in the CE). Training steps only:
    # the val loss (model.eval()) stays plain CE, so it is comparable across arms.
    train_ce = LigerFusedLinearCrossEntropyLoss(softcap=softcap, use_token_scaling=True) if token_scaling else fused_ce
    # E4B: the tensors autograd keeps for backward (with checkpointing: each layer's input) wait in
    # pinned CPU memory instead of on the GPU; only the model forward, not the loss
    saved = (lambda: torch.autograd.graph.save_on_cpu(pin_memory=True)) if offload_activations else contextlib.nullcontext

    class FusedCETrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            # final-norm output via a hook: output_hidden_states=True would keep every layer's output on the GPU
            with final_hidden(model) as grab, saved():
                masks = attention_masks(model, inputs["input_ids"].shape[1])     # None under plain sdpa
                out = model(input_ids=inputs["input_ids"], logits_to_keep=1,
                            **({} if masks is None else {"attention_mask": masks}))
            h = grab["h"][:, :-1]                         # position t predicts t+1
            y = inputs["labels"][:, 1:]
            W = getattr(model, "module", model).get_output_embeddings().weight   # tied to the input embedding; .module: DDP
            h = h.to(W.dtype)                              # Trainer autocast leaves h in fp32
            ce = train_ce if model.training else fused_ce
            loss = weighted(ce(W, h.reshape(-1, h.shape[-1]), y.reshape(-1)), inputs)
            return (loss, out) if return_outputs else loss

    return FusedCETrainer


# ----------------------------------------------------------------------------- DDP: offloaded parts back to the CPU
def make_reoffload_callback():
    """Under DDP Trainer() moves the whole model to the rank's GPU (model.to(args.device); with one GPU it skips
    that: hf_device_map "cuda" != "cuda:0" reads as model-parallel), the CPU-offloaded per-layer embeddings and
    towers included (measured 2026-11-18: 9.6 GB -> 16.2 GB). At train begin they go to the CPU again; the hooks of
    gemma_lora.ple_on_cpu are still in place."""
    from transformers import TrainerCallback

    from gemma_lora import base_of

    class Reoffload(TrainerCallback):
        def on_train_begin(self, args, state, control, model=None, **kw):
            m = base_of(model).model
            for mod in (m.language_model.embed_tokens_per_layer, getattr(m, "audio_tower", None), getattr(m, "vision_tower", None)):
                if mod is not None:
                    mod.to("cpu")
            torch.cuda.empty_cache()
            if state.is_world_process_zero:
                print(f"REOFFLOAD per-layer embeddings + towers to CPU | {torch.cuda.memory_allocated() / 1e9:.1f} GB on GPU",
                      flush=True)

    return Reoffload()


# ----------------------------------------------------------------------------- validation loss
def make_val_callback(rows: list[dict], every: int, collator, on_result=None):
    """A TrainerCallback computing the trainer's own loss on `rows` (PackedDataset rows) every `every` optimizer steps
    and at the end. Call .bind(trainer) once the trainer exists. on_result(dict) is called with every result."""
    from transformers import TrainerCallback

    class ValLoss(TrainerCallback):
        def __init__(self):
            self.trainer, self.results, self.last_step = None, [], None

        def bind(self, trainer):
            self.trainer = trainer
            return self

        @torch.no_grad()
        def evaluate(self, step: int) -> dict:
            tr = self.trainer
            model = tr.model_wrapped if tr.model_wrapped is not None else tr.model
            if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                # a forward through the DDP wrapper broadcasts the module buffers to the other ranks, which are not
                # listening while rank 0 validates alone: sft_v7_mini (2026-11-18) hung after its step-20 val
                model = model.module
            was_training = model.training
            model.eval()
            if not self.results and torch.cuda.is_available():       # once: what sits on the GPU before the val pass
                size = lambda ts, kind: sum(t.numel() * t.element_size() for t in ts if t.device.type == kind) / 1e9
                ts = list(model.parameters()) + list(model.buffers())
                print(f"MEM before first val: allocated {torch.cuda.memory_allocated() / 1e9:.2f} GB, reserved "
                      f"{torch.cuda.memory_reserved() / 1e9:.2f} GB, weights on gpu {size(ts, 'cuda'):.2f} GB, "
                      f"on cpu {size(ts, 'cpu'):.2f} GB, peak so far {torch.cuda.max_memory_allocated() / 1e9:.2f} GB",
                      flush=True)
            tot = n_tok = 0.0
            seq_losses = []
            try:
                for row in rows:
                    inputs = tr._prepare_inputs(collator([row]))
                    n = int((inputs["labels"][:, 1:] != -100).sum())
                    with tr.compute_loss_context_manager():
                        loss = float(tr.compute_loss(model, inputs))
                    del inputs
                    seq_losses.append(loss)
                    tot += loss * n
                    n_tok += n
            finally:
                model.train(was_training)
            on_gpu = torch.cuda.is_available()    # not the first parameter's device: under DDP that one is offloaded
            peak = torch.cuda.max_memory_allocated() / 1e9 if on_gpu else 0.0
            if on_gpu:
                torch.cuda.empty_cache()      # hand the val pass's transient blocks back before training resumes
            res = {"step": step, "val_loss": tot / max(n_tok, 1), "val_seq_mean": sum(seq_losses) / max(len(rows), 1),
                   "tokens": int(n_tok), "sequences": len(rows), "peak_gb": round(peak, 2)}
            self.results.append(res)
            self.last_step = step
            print(f"VAL step={step} val_loss={res['val_loss']:.4f} seq_mean={res['val_seq_mean']:.4f} "
                  f"tokens={res['tokens']} sequences={res['sequences']} peak_gb={res['peak_gb']}", flush=True)
            # trainer.log -> CallbackHandler.on_log clears control.should_log on the trainer's shared control object,
            # which would swallow the train-loss log of this very step: keep the flags as they were
            ctl = tr.control
            flags = (ctl.should_log, ctl.should_evaluate, ctl.should_save)
            tr.log({"val_loss": res["val_loss"], "val_seq_mean": res["val_seq_mean"]})
            tr.control.should_log, tr.control.should_evaluate, tr.control.should_save = flags
            if on_result:
                on_result(res)
            return res

        def on_step_end(self, args, state, control, **kw):
            if not state.is_world_process_zero:              # DDP: rank 0 validates
                return
            last = state.max_steps > 0 and state.global_step >= state.max_steps
            if (every > 0 and state.global_step % every == 0) or last:
                self.evaluate(state.global_step)

        def on_train_end(self, args, state, control, **kw):
            if not state.is_world_process_zero:
                return
            if self.last_step != state.global_step:          # the end was not a scheduled step: evaluate it now
                self.evaluate(state.global_step)

    return ValLoss()


# ----------------------------------------------------------------------------- main
def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--max-steps", type=int, default=-1, help="stop after N optimizer steps (smoke test)")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config keys")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    smoke = args.max_steps > 0
    out_dir = ROOT / cfg["output_dir"] / ("smoke" if smoke else "")
    out_dir.mkdir(parents=True, exist_ok=True)

    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import AutoTokenizer, DataCollatorForSeq2Seq, TrainingArguments

    report = "none" if args.no_wandb else "wandb"
    if report == "wandb":
        os.environ["WANDB_ENTITY"] = cfg["wandb"]["entity"]
        os.environ["WANDB_PROJECT"] = cfg["wandb"]["project"]

    tok = AutoTokenizer.from_pretrained(ROOT / cfg["model_dir"])
    data = PackedDataset(ROOT / cfg["data"], tok)
    print("data:", data.summary())

    meta = {"config": cfg, "git": git_sha(), "data": data.summary(), "smoke": smoke}
    val = None
    if cfg.get("val_data"):
        val = PackedDataset(ROOT / cfg["val_data"], tok)
        meta.update(val_data=val.summary(), val=[])
        print("val:", val.summary())
    write_meta = lambda: RANK == 0 and (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    write_meta()

    model = load_model(cfg)
    t = cfg["train"]
    if WORLD > 1:
        meta["ddp"] = {"world": WORLD, "sequences_per_step": WORLD * t["grad_accum"]}
        print(f"DDP rank {RANK} of {WORLD}: {WORLD * t['grad_accum']} sequences per optimizer step", flush=True)
    targs = TrainingArguments(
        output_dir=str(out_dir), run_name=cfg["run_name"] + ("_smoke" if smoke else ""), report_to=report,
        per_device_train_batch_size=1, gradient_accumulation_steps=t["grad_accum"],
        num_train_epochs=t["epochs"], max_steps=args.max_steps,
        learning_rate=t["lr"], lr_scheduler_type=t["scheduler"], warmup_ratio=t["warmup_ratio"],
        weight_decay=t["weight_decay"], max_grad_norm=t["max_grad_norm"], seed=t["seed"],
        bf16=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        # train.grad_checkpoint (default true): false keeps every layer's activations for backward instead of
        # recomputing them (one forward less per sequence, more memory); speed test 2026-11-18
        gradient_checkpointing=bool(t.get("grad_checkpoint", True)),
        logging_steps=1, save_only_model=True,
        # train.save_steps (2026-11-16): a checkpoint every N optimizer steps instead of one per epoch
        save_strategy="no" if smoke else ("steps" if t.get("save_steps") else "epoch"), save_steps=t.get("save_steps") or 500,
        dataloader_num_workers=0, remove_unused_columns=False,
        # DDP: every LoRA weight is in the loss (skip_kv_shared), and the search for unused ones breaks checkpointing
        ddp_find_unused_parameters=False if WORLD > 1 else None,
        # the buffers are constants (no running statistics), and those of the CPU-offloaded modules cannot go through
        # NCCL ("No backend type associated with device type cpu")
        ddp_broadcast_buffers=False if WORLD > 1 else None,
    )
    collator = DataCollatorForSeq2Seq(tok, label_pad_token_id=-100)
    trainer = make_trainer_cls(t["logit_softcap"], cfg.get("offload_activations", False),
                               bool(t.get("token_scaling", False)))(
        model=model, args=targs, train_dataset=data, data_collator=collator,
    )
    trainer.model_accepts_loss_kwargs = False      # see module docstring: loss
    if val is not None:                            # see module docstring: validation loss
        def on_val(res):
            meta["val"].append(res)
            write_meta()
        trainer.add_callback(make_val_callback(val.rows, int(cfg.get("val_every", 7)), collator, on_val)
                             .bind(trainer))
    if cfg.get("offload_ple"):
        # one GPU too since 2026-11-18: load_base undoes the dispatch, so Trainer() moves everything to the GPU.
        # First in the list: it must run before any other callback does a forward pass at train begin.
        trainer.callback_handler.callbacks.insert(0, make_reoffload_callback())

    torch.cuda.reset_peak_memory_stats()
    # config sdpa_flash (default false): also allow the flash kernel where torch can use it; the math kernel never
    kernels = [SDPBackend.EFFICIENT_ATTENTION] + ([SDPBackend.FLASH_ATTENTION] if cfg.get("sdpa_flash") else [])
    with sdpa_kernel(kernels):
        result = trainer.train()
    peak = torch.cuda.max_memory_allocated() / 1e9
    if RANK != 0:                                    # DDP: rank 0 writes the adapter and the summary
        return

    model.save_pretrained(out_dir / "adapter")
    tok.save_pretrained(out_dir / "adapter")
    meta.update(train_loss=result.training_loss, steps=result.global_step, peak_gb=round(peak, 1))
    if val is not None and meta["val"]:
        meta["val_loss"] = meta["val"][-1]["val_loss"]
    write_meta()
    print(f"DONE steps={result.global_step} train_loss={result.training_loss:.4f} "
          f"peak={peak:.1f}GB adapter={out_dir / 'adapter'}"
          + (f" val_loss={meta['val_loss']:.4f}" if meta.get("val_loss") is not None else ""))


if __name__ == "__main__":
    main()
