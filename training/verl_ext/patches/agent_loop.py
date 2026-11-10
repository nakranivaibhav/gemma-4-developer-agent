"""Patches on verl's agent loop output: a multi-turn row carries the sampler's kept-set heads and T6's `back`
(docs/async_rl.md 6). Each patch wraps a verl function and marks it (registry.mark)."""
from __future__ import annotations

from types import ModuleType

from training.verl_ext.patches.registry import mark, patch, when_imported


@patch("T9")
def multi_turn_rows_carry_heads() -> None:
    """AgentLoopOutput.as_dict raises when a row with heads has num_turns > 2 ("rollout.topk_log_probs supports the
    single-turn agent loop only", agent_loop.py:168): a multi-turn row holds tool output between model turns, which
    has no heads. Our rows (training/verl_ext/rows.py) put a head on every response token, verl's dummy head where
    nothing is trained, so the heads line up with the response; as_dict still checks their count. The wrapper hides
    the turn count from that one check and puts it back in the result.

    T6's field: `back` (one int per row token, rows.py) moves from extra_fields to the row's own fields, where T4
    reads it (ops/kept_step.py); so do T20's `turn_floor` (one float per response token, nan = none), which T7
    reads (patches/trainer.py), and H4's `token_versions` (one int per response token: the policy version that
    sampled a trained token, -1 elsewhere), which M1 reads (ops/kept_step.py). Test: test_agent_loop_replay.py.
    """
    def apply(mod: ModuleType) -> None:
        cls = mod.AgentLoopOutput
        orig = cls.as_dict

        def as_dict(self):
            import torch

            turns = self.num_turns
            if self.extra_fields.get("response_topk_ids") is not None:
                self.num_turns = min(turns, 2)
            try:
                out = orig(self)
            finally:
                self.num_turns = turns
            if "num_turns" in out:
                out["num_turns"] = turns
            P, R = out["prompts"].size(0), out["responses"].size(0)
            back = out["extra_fields"].pop("back", None)
            if back is not None:
                back = torch.as_tensor(back, dtype=torch.long)
                if back.shape != (P + R,):
                    raise ValueError(f"verl_ext T6: back has {tuple(back.shape)} entries, the row {P} + {R} tokens")
                out["back"] = back
            floor = out["extra_fields"].pop("turn_floor", None)
            if floor is not None:
                floor = torch.as_tensor(floor, dtype=torch.float32)
                if floor.shape != (R,):
                    raise ValueError(f"verl_ext T20: turn_floor has {tuple(floor.shape)} entries, the response {R}")
                out["turn_floor"] = floor
            versions = out["extra_fields"].pop("token_versions", None)
            if versions is not None:
                versions = torch.as_tensor(versions, dtype=torch.long)
                if versions.shape != (R,):
                    raise ValueError(f"verl_ext H4: token_versions has {tuple(versions.shape)} entries, the "
                                     f"response {R}")
                out["token_versions"] = versions
            return out

        cls.as_dict = mark(as_dict, orig, "T9")

    when_imported("verl.experimental.agent_loop.agent_loop", apply)
