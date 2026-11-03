"""Helper for test_support.py, run with envs/harness/bin/python (the env that has vLLM 0.19.1; it has no pytest):
logprob.support_keep vs vLLM's own top-k/top-p masks on the same rows. Prints one JSON line per vLLM implementation.

usage: envs/harness/bin/python -I training/rl/tests/vllm_keep_check.py [--cuda]
  --cuda: also vLLM's Triton kernel (apply_top_k_top_p_triton, what vLLM uses for batches of >= 8 rows on the GPU).
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from training.rl.logprob import select_support  # noqa: E402
from training.rl.tests.support_rows import rows  # noqa: E402


def ours(z: torch.Tensor, k: int, p: float) -> torch.Tensor:
    """The trainer's S on these logits: logprob.select_support (top k + 16, widened on tie overflow, support_keep)."""
    idx, keep, _ = select_support(z, k, p)
    return torch.zeros_like(z, dtype=torch.bool).scatter_(1, idx, keep)


def tie_superset(z: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Rows where ours (a) keeps every token vLLM (b) keeps plus tokens exactly tied with vLLM's smallest kept logit:
    the top-p cut fell inside a tie group, where vLLM's choice depends on its unstable sort's order among equal values
    and support_keep keeps the whole group. Any other difference is a real mismatch."""
    out = []
    for r in range(z.shape[0]):
        extra = a[r] & ~b[r]
        ok = not (b[r] & ~a[r]).any() and bool(extra.any()) and bool((z[r][extra] == z[r][b[r]].min()).all())
        out.append(ok)
    return torch.tensor(out, dtype=torch.bool)


def compare(name, fn, device):
    res = {"impl": name, "rows": 0, "equal": 0, "tie_superset": 0, "mismatch": 0, "examples": []}
    for case, z, k, p in rows(device):
        mine = ours(z, k, p)
        theirs = torch.isfinite(fn(z.clone(), torch.full((z.shape[0],), min(k, z.shape[1]), device=device, dtype=torch.long),
                                   torch.full((z.shape[0],), p, device=device, dtype=torch.float32)))
        eq = (mine == theirs).all(-1)
        amb = tie_superset(z.cpu(), mine.cpu(), theirs.cpu()) & ~eq.cpu()
        res["rows"] += z.shape[0]
        res["equal"] += int(eq.sum())
        res["tie_superset"] += int(amb.sum())
        if amb.any():
            res.setdefault("tie_superset_by_case", {})[case] = int(amb.sum())
        bad = (~eq.cpu()) & ~amb
        res["mismatch"] += int(bad.sum())
        sup = ((theirs & ~mine).sum(-1) == 0).cpu() & bad          # ours keeps all theirs, plus some
        res["mismatch_ours_superset"] = res.get("mismatch_ours_superset", 0) + int(sup.sum())
        if bad.any():
            res.setdefault("mismatch_by_case", {})[case] = int(bad.sum())
        for r in bad.nonzero()[:3, 0].tolist():
            res["examples"].append({"case": case, "row": r, "ours": int(mine[r].sum()), "vllm": int(theirs[r].sum())})
    return res


def sampler_check(name, device):
    """vLLM's sampler (TopKTopPSampler.forward_native, our serving path) with logprobs_mode raw vs processed on the
    same logits and the same per-row seeded generators: the sampled ids must be identical (the mode only changes what
    is reported). On the CPU only batches of < 8 rows (vLLM sends >= 8 to its Triton kernel, CUDA only)."""
    from vllm.v1.sample.ops.topk_topp_sampler import TopKTopPSampler, apply_top_k_top_p
    res = {"impl": name, "rows": 0, "same_ids": 0, "processed_is_log_softmax_of_kept": True}
    for case, z, k, p in rows(device):
        if device == "cpu":
            z = z[:7]
        n = z.shape[0]
        kt = torch.full((n,), min(k, z.shape[1]), device=device, dtype=torch.long)
        pt = torch.full((n,), p, device=device, dtype=torch.float32)
        ids = {}
        for mode in ("raw_logprobs", "processed_logprobs"):
            for rep in range(2):
                gens = {i: torch.Generator(device=device).manual_seed(1000 * rep + i) for i in range(n)}
                out, lp = TopKTopPSampler(mode).forward_native(z.clone(), gens, kt, pt)
                ids[(mode, rep)] = out
                if mode == "processed_logprobs" and rep == 0:
                    kept = torch.isfinite(apply_top_k_top_p(z.clone(), kt, pt))   # what vLLM kept itself
                    ref = z.masked_fill(~kept, float("-inf")).log_softmax(-1)
                    got = lp.gather(1, out[:, None])[:, 0]
                    want = ref.gather(1, out[:, None])[:, 0]
                    res["processed_is_log_softmax_of_kept"] &= bool(torch.allclose(got, want, atol=1e-5))
        for rep in range(2):
            res["rows"] += n
            res["same_ids"] += int((ids[("raw_logprobs", rep)] == ids[("processed_logprobs", rep)]).sum())
    return res


def sampler_forward_check(device="cuda"):
    """vLLM's whole Sampler.forward, the way the server calls it for RL requests: bf16 logits (after the softcap), fp32
    temperature 0.7 inside the sampler, top-k/top-p, logprobs asked (max_num_logprobs 0); seeded per-row generators AND
    no seed (generators = {}, the global CUDA RNG: RL requests send no seed). raw vs processed with the same RNG state:
    identical ids? processed logprob == log_softmax over vLLM's kept set at T? Batch 4 (PyTorch top-k/top-p path) and
    8 / 24 / 48 (Triton). Rows: the synthetic cases, tiled to the batch size (QA1 ran the same on real rows)."""
    from vllm.v1.sample.logits_processor import LogitsProcessors
    from vllm.v1.sample.metadata import SamplingMetadata
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
    from vllm.v1.sample.sampler import Sampler
    T, k, p = 0.7, 64, 0.95

    def md(n, seeded):
        return SamplingMetadata(
            temperature=torch.full((n,), T, device=device), all_greedy=False, all_random=True,
            top_p=torch.full((n,), p, device=device), top_k=torch.full((n,), k, device=device, dtype=torch.int32),
            generators={i: torch.Generator(device=device).manual_seed(i) for i in range(n)} if seeded else {},
            max_num_logprobs=0, no_penalties=True, prompt_token_ids=None,
            frequency_penalties=torch.zeros(n, device=device), presence_penalties=torch.zeros(n, device=device),
            repetition_penalties=torch.ones(n, device=device), output_token_ids=[[] for _ in range(n)],
            allowed_token_ids_mask=None, bad_words_token_ids={}, logitsprocs=LogitsProcessors())

    pools = [z for _, z, _, _ in rows(device) if z.shape[1] >= k]
    raw_s, proc_s = Sampler("raw_logprobs"), Sampler("processed_logprobs")
    res = {"impl": "sampler_forward_cuda", "rows": 0, "same_ids": 0, "processed_is_log_softmax_of_kept": True}
    for n in (4, 8, 24, 48):
        for rep in range(10):
            pool = pools[rep % len(pools)]
            a = (rep * 13) % max(1, pool.shape[0] - n)
            sub = pool[a:a + n]
            if sub.shape[0] < n:
                sub = sub.repeat((n + sub.shape[0] - 1) // sub.shape[0], 1)[:n]
            l = (sub * T).bfloat16()
            for seeded in (False, True):
                torch.cuda.manual_seed(1234 + rep)
                o_raw = raw_s(l.clone(), md(n, seeded))
                torch.cuda.manual_seed(1234 + rep)
                o_proc = proc_s(l.clone(), md(n, seeded))
                ids_r, ids_p = o_raw.sampled_token_ids[:, 0], o_proc.sampled_token_ids[:, 0]
                res["rows"] += n
                res["same_ids"] += int((ids_r == ids_p).sum())
                zt = l.float() / torch.tensor(T, dtype=torch.float32, device=device)
                kept = torch.isfinite(apply_top_k_top_p(zt.clone(), torch.full((n,), k, device=device),
                                                        torch.full((n,), p, device=device)))
                want = zt.masked_fill(~kept, float("-inf")).log_softmax(-1).gather(1, ids_p.long()[:, None])[:, 0]
                got = o_proc.logprobs_tensors.logprobs[:, 0]
                res["processed_is_log_softmax_of_kept"] &= bool(torch.allclose(got, want, atol=1e-5))
    return res


def main():
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
    print(json.dumps(compare("pytorch_cpu", apply_top_k_top_p_pytorch, "cpu")), flush=True)
    print(json.dumps(sampler_check("sampler_cpu", "cpu")), flush=True)
    if "--cuda" in sys.argv:
        print(json.dumps(sampler_check("sampler_cuda", "cuda")), flush=True)
        print(json.dumps(sampler_forward_check("cuda")), flush=True)
        from vllm.v1.sample.ops.topk_topp_triton import apply_top_k_top_p_triton
        print(json.dumps(compare("pytorch_cuda", apply_top_k_top_p_pytorch, "cuda")), flush=True)
        print(json.dumps(compare("triton_cuda", apply_top_k_top_p_triton, "cuda")), flush=True)


if __name__ == "__main__":
    main()
