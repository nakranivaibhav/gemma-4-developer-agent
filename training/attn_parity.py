"""Gradient parity of attention "sdpa_swa" against the trainer's "sdpa" path on real packed sequences (2026-11-18).

GPU mode (default): for each picked sequence, the trainer's loss (liger fused CE on the final hidden state, softcap,
the spans) and its LoRA gradient, once per attention implementation, on ONE loaded model (set_attn_implementation
switches it), in bf16 autocast with gradient checkpointing as the Trainer runs it, train mode with every dropout set
to 0 so no dropout draw differs (in eval mode transformers switches checkpointing off). Printed per sequence: tokens,
loss, seconds of forward + backward, peak GB, and between the gradients: cosine and norm ratio.

Truth mode (--device cpu, or --fp32 on the GPU): the same model with its bf16 weight values held in fp32, no
autocast (on the CPU a plain softcapped cross-entropy). --save DIR writes each gradient as
DIR/<index>_<tokens>_<impl>.pt. A bf16 run with --truth DIR compares every gradient with
DIR/<index>_<tokens>_<truth impl>.pt (cosine, norm ratio); index = position in the length-sorted --data file.

Both modes set every LoRA weight from one CPU generator (seed 0; B = 0 at init would leave the A matrices without a
gradient), so a CPU run and a GPU run hold the same adapter.

usage: envs/sft/bin/python training/attn_parity.py --data <packed.jsonl> [--n 4 | --idx 3,5] [--impls sdpa,sdpa_swa]
         [--flash] [--no-gc] [--device cpu --threads 64 --save DIR] [--truth DIR --truth-impl sdpa_swa]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "configs/sft_e4b_dagger.yaml"))
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=4, help="sequences: the shortest, the longest and n-2 spread between")
    ap.add_argument("--idx", default=None, help="instead of --n: indexes into the sequences sorted by length, e.g. 3,5")
    ap.add_argument("--impls", default="sdpa,sdpa_swa")
    ap.add_argument("--flash", action="store_true", help="also allow the flash SDPA kernel")
    ap.add_argument("--no-gc", action="store_true", help="no gradient checkpointing")
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--b-std", type=float, default=0.01, help="std of the LoRA B values; 0 = an adapter at init (only B gets a gradient)")
    ap.add_argument("--adapter", default=None, help="a saved LoRA folder instead of the random one")
    ap.add_argument("--layer-block", type=int, default=6, help="layers per block in the per-layer comparison")
    ap.add_argument("--resid-fp32", action="store_true", help="bf16 run: the hidden state between layers in fp32 "
                    "(cast once before layer 0; the adds and norms then stay fp32, the linears stay bf16)")
    ap.add_argument("--loss-fp32", action="store_true", help="bf16 run: the LM head and the cross-entropy in fp32")
    ap.add_argument("--fp32", action="store_true", help="on the GPU: fp32 weights (bf16 values), no autocast")
    ap.add_argument("--save", default=None)
    ap.add_argument("--truth", default=None)
    ap.add_argument("--truth-impl", default="sdpa_swa")
    a = ap.parse_args()
    import sft_train as st
    from gemma_lora import attention_masks, base_of, final_hidden, load_base
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import AutoTokenizer

    cpu = a.device == "cpu"
    cfg = st.load_config(Path(a.config), ["offload_ple=true", "offload_activations=false"])
    tok = AutoTokenizer.from_pretrained(st.ROOT / cfg["model_dir"])
    rows = sorted(st.PackedDataset(Path(a.data), tok).rows, key=lambda r: len(r["input_ids"]))
    idx = [int(x) for x in a.idx.split(",")] if a.idx else sorted({round(i * (len(rows) - 1) / (a.n - 1)) for i in range(a.n)})
    impls = a.impls.split(",")
    if cpu:
        torch.set_num_threads(a.threads)
        cfg = {**cfg, "offload_ple": False}
        import gemma_lora
        real = gemma_lora.load_base
        gemma_lora.load_base = lambda d, **kw: real(d, **{**kw, "device": "cpu", "offload_ple": False})   # sft_train asks for "cuda"
        model = st.load_model(cfg).float()
    else:
        model = st.load_model(cfg)
        if a.fp32:
            model = model.float()
    full = cpu or a.fp32
    g = torch.Generator().manual_seed(0)
    if a.adapter:
        st.load_init_adapter(model, a.adapter)
    for n, p in model.named_parameters():
        if p.requires_grad and not a.adapter:
            p.data.copy_((torch.randn(p.shape, generator=g) * (a.b_std if "lora_B" in n else 0.02)).to(torch.bfloat16).to(p))
    if not a.no_gc:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if a.resid_fp32:
        def to_f32(mod, args, kwargs):
            if args:
                return (args[0].float(), *args[1:]), kwargs
            return args, {**kwargs, "hidden_states": kwargs["hidden_states"].float()}
        base_of(model).model.language_model.layers[0].register_forward_pre_hook(to_f32, with_kwargs=True)
    model.train()                                   # transformers checkpoints only in train mode
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    cap = cfg["train"]["logit_softcap"]
    if not cpu:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
        ce = LigerFusedLinearCrossEntropyLoss(softcap=cap)
    params = [p for p in model.parameters() if p.requires_grad]
    kernels = [SDPBackend.EFFICIENT_ATTENTION] + ([SDPBackend.FLASH_ATTENTION] if a.flash else [])
    dev = a.device

    def run(row, impl):
        base_of(model).set_attn_implementation(impl)
        ids = torch.tensor([row["input_ids"]], device=dev)
        y = torch.tensor([row["labels"]], device=dev)[:, 1:]
        model.zero_grad(set_to_none=True)
        if not cpu:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        masks = attention_masks(model, ids.shape[1])
        kw = {} if masks is None else {"attention_mask": masks}
        W = model.get_output_embeddings().weight
        if cpu:
            with final_hidden(model) as grab:
                model(input_ids=ids, logits_to_keep=1, **kw)
            h = grab["h"][:, :-1]
            keep = y[0] != -100
            logits = h[0][keep] @ W.T
            loss = torch.nn.functional.cross_entropy(torch.tanh(logits / cap) * cap, y[0][keep])
        else:
            with sdpa_kernel(kernels), torch.autocast("cuda", dtype=torch.bfloat16, enabled=not full):
                with final_hidden(model) as grab:
                    model(input_ids=ids, logits_to_keep=1, **kw)
                h = grab["h"][:, :-1]
                if not a.loss_fp32:
                    loss = ce(W, h.to(W.dtype).reshape(-1, h.shape[-1]), y.reshape(-1))
            if a.loss_fp32:
                loss = ce(W.float(), h.float().reshape(-1, h.shape[-1]), y.reshape(-1))
        loss.backward()
        if not cpu:
            torch.cuda.synchronize()
        gr = torch.cat([p.grad.detach().float().flatten() for p in params])
        return float(loss), gr, time.time() - t0, 0.0 if cpu else torch.cuda.max_memory_allocated() / 1e9

    cmp = lambda x, y: (round(float(torch.nn.functional.cosine_similarity(x.double(), y.double(), dim=0)), 6),
                        round(float(y.double().norm() / x.double().norm()), 4))
    if not cpu:
        for impl in impls:
            run(rows[idx[0]], impl)                                              # warm every path
    if a.save:
        Path(a.save).mkdir(parents=True, exist_ok=True)
    names = [(n, p.numel()) for n, p in model.named_parameters() if p.requires_grad]
    layer_of = lambda n: int(n.split(".layers.")[1].split(".")[0]) if ".layers." in n else -1

    def by_layer(t, g):                                  # cosine and norm ratio to the truth, per block of 6 layers
        out, o, acc = [], 0, {}
        for n, k in names:
            acc.setdefault(layer_of(n) // a.layer_block, []).append((o, o + k)); o += k
        for b in sorted(acc):
            x = torch.cat([t[i:j] for i, j in acc[b]]); y = torch.cat([g[i:j] for i, j in acc[b]])
            out.append([b * a.layer_block, *cmp(x, y)])
        return out
    for i in idx:
        r = rows[i]
        T = len(r["input_ids"])
        rec, grads = {"tokens": T}, {}
        for impl in impls:
            l, gr, t, m = run(r, impl)
            grads[impl] = gr
            rec.update({f"loss_{impl}": round(l, 5), f"s_{impl}": round(t, 2), f"peak_gb_{impl}": round(m, 1)})
            if a.save:
                torch.save(gr.cpu(), Path(a.save) / f"{i}_{T}_{impl}.pt")
        for impl in impls[1:]:
            rec[f"cos_{impls[0]}_vs_{impl}"], rec[f"norm_{impl}_over_{impls[0]}"] = cmp(grads[impls[0]], grads[impl])
        tp = Path(a.truth) / f"{i}_{T}_{a.truth_impl}.pt" if a.truth else None
        if tp is not None and tp.exists():
            tr = torch.load(tp).to(dev)
            for impl in impls:
                rec[f"cos_truth_vs_{impl}"], rec[f"norm_{impl}_over_truth"] = cmp(tr, grads[impl])
                rec[f"layers_{impl}"] = by_layer(tr, grads[impl])
        print("PARITY", json.dumps(rec), flush=True)
    print(f"PARITY_DONE device {a.device} fp32 {full} impls {impls} flash {a.flash} gc {not a.no_gc}")


if __name__ == "__main__":
    main()
