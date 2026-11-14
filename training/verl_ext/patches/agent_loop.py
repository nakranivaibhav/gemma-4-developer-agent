"""Patches on verl's agent loop output: a multi-turn row carries the sampler's kept-set heads and T6's `back`
(docs/async_rl.md 6); with distillation on, the teacher scores every row of a try (docs/opd.md). Each patch wraps a
verl function and marks it (registry.mark)."""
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


@patch("O1")
def teacher_scores_every_row() -> None:
    """With distillation on, the teacher scores each row a try gives, not only its last.

    Our agent loop returns one AgentLoopOutput per row (training/verl_ext/rows.py: one per segment, or the reward
    row). verl's v1 worker asks the teacher for the last output only (agent_loop_tq.py _agent_loop_postprocess,
    "TODO: Support output:list[AgentLoopOutput]"), so the other rows would reach the actor with no teacher_logprobs.
    The wrapper scores the others with verl's own per-output call, all at once, then runs verl's postprocess, which
    scores the last. verl's call does nothing for validation or with distillation off. Test: test_opd.py.
    """
    def apply(mod: ModuleType) -> None:
        cls = mod.AgentLoopWorkerTQ
        orig = cls._agent_loop_postprocess

        async def _agent_loop_postprocess(self, output, validate, **kwargs):
            await score_rows_but_last(self, output, validate, kwargs)
            return await orig(self, output, validate, **kwargs)

        cls._agent_loop_postprocess = mark(_agent_loop_postprocess, orig, "O1")

    when_imported("verl.trainer.ppo.v1.agent_loop_tq", apply)


async def score_rows_but_last(worker, output, validate: bool, kwargs: dict) -> None:
    """O1: the teacher's log-probs for every output but the last, all requests at once, by verl's own call."""
    import asyncio

    if isinstance(output, list) and len(output) > 1:
        await asyncio.gather(*(worker._compute_teacher_logprobs(
            o, prompt_ids=o.prompt_ids, response_ids=o.response_ids, validate=validate, sample_kwargs=kwargs)
            for o in output[:-1]))
