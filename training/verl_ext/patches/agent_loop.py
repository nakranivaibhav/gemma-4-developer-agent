"""Patches on verl's agent loop output: a multi-turn row carries the sampler's kept-set heads and T6's `back`
(docs/async_rl.md 6); with distillation on, the teacher scores every row of a try (docs/opd.md). Each patch wraps a
verl function and marks it (registry.mark)."""
from __future__ import annotations

import logging
from types import ModuleType

from training.verl_ext.patches.registry import mark, patch, when_imported

log = logging.getLogger(__name__)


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
    verl declares the worker with @ray.remote, so the module's AgentLoopWorkerTQ is Ray's ActorClass wrapper and a
    method set on it never reaches the actor (smoke B tries 2-4, 2026-11-14: the rows reached the actor with no
    teacher log-probs). The wrapper goes on the class Ray builds the actor from (actor_class).
    """
    def apply(mod: ModuleType) -> None:
        cls = actor_class(mod.AgentLoopWorkerTQ)
        orig = cls._agent_loop_postprocess

        async def _agent_loop_postprocess(self, output, validate, **kwargs):
            await score_rows_but_last(self, output, validate, kwargs)
            return await orig(self, output, validate, **kwargs)

        cls._agent_loop_postprocess = mark(_agent_loop_postprocess, orig, "O1")

    when_imported("verl.trainer.ppo.v1.agent_loop_tq", apply)


@patch("T25")
def prompts_dealt_to_the_workers_in_turn() -> None:
    """verl cuts a batch of prompts into one chunk per agent-loop worker and hands chunk i to worker i
    (AgentLoopManagerTQ.generate_sequences). A batch with fewer prompts than workers gives fewer chunks, and they go
    to the first workers every time. The prompts that replace dropped groups come one to a few per call, so nearly
    all of them reached worker 0: in run fs3 it held 87 running tries, its whole share of the slots, while the other
    seven held 3 to 8, and 100 to 450 tries waited for a slot (docs/fast_step.md, 2026-11-15). Here a call starts at
    the worker after the last one the call before used; the chunks are verl's. Test: test_deal.py.
    """
    def apply(mod: ModuleType) -> None:
        cls = mod.AgentLoopManagerTQ
        orig = cls.generate_sequences

        def generate_sequences(self, prompts) -> None:
            workers = self.agent_loop_workers
            chunks = prompts.chunk(len(workers))
            start = getattr(self, "verl_ext_next_worker", 0)
            self.verl_ext_next_worker = (start + len(chunks)) % len(workers)
            mod.ray.get([workers[(start + i) % len(workers)].generate_sequences.remote(chunk)
                         for i, chunk in enumerate(chunks)])

        cls.generate_sequences = mark(generate_sequences, orig, "T25")

    when_imported("verl.trainer.ppo.v1.agent_loop_tq", apply)


def actor_class(obj):
    """The class Ray builds an actor from, or obj itself when it is a plain class. For a @ray.remote class that is
    __ray_metadata__.modified_class: a subclass Ray makes at decoration, holding its own copy of every method
    (ray/actor.py _modify_class), pickled to each actor's process. A patch on the original class never reaches it."""
    from ray.actor import ActorClass

    if not isinstance(obj, ActorClass):
        return obj
    return obj.__ray_metadata__.modified_class


async def score_rows_but_last(worker, output, validate: bool, kwargs: dict) -> None:
    """O1: the teacher's log-probs for every output but the last, all requests at once, by verl's own call."""
    import asyncio

    global _O1_SEEN
    rows = output if isinstance(output, list) else [output]
    if not _O1_SEEN:
        _O1_SEEN = True
        log.warning("verl_ext O1: first try in this worker: %d rows, distillation_enabled=%s, validate=%s",
                    len(rows), getattr(worker, "distillation_enabled", None), validate)
    if len(rows) > 1:
        await asyncio.gather(*(worker._compute_teacher_logprobs(
            o, prompt_ids=o.prompt_ids, response_ids=o.response_ids, validate=validate, sample_kwargs=kwargs)
            for o in rows[:-1]))
        if getattr(worker, "distillation_enabled", False) and not validate:
            bare = [i for i, o in enumerate(rows[:-1]) if o.extra_fields.get("teacher_logprobs") is None]
            if bare:
                raise RuntimeError(f"verl_ext O1: rows {bare} of {len(rows)} got no teacher log-probs")


_O1_SEEN = False
