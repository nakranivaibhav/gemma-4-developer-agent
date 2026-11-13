"""The RL loop: for each step k, with policy vk (init adapter for k = 0, else step k-1's adapter_out):

  agent    copy the base agent with vk as adapters/main_lora                  -> step_k/agent/, policy sha
  eval     (every eval.every steps) vk on the test tasks: Kaggle ones local,
           outside ones (eval.outside_tasks) on the sandbox VM                -> step_k/eval.done
  scan     (every scan.every steps, k > 0) scan.tries tries of the scan tasks
           not in the pool; the ones solved in the clock join the pool       -> <run>/pool.txt, step_k/scan.done
  rollout  rollout.tries tries of every POOL task, TITO capture, own ledger   -> runs/rl_<name>_s<k>_p*/, ledger
           (sampling.groups > 0: dynamic sampling instead, training/rl/sampler.py: groups from the pool and the
           outside candidates until that many mixed groups are done        -> runs/rl_<name>_s<k>_{k,o}*/, sampled.json)
  batch    reward, advantage (verl), segments                                 -> step_k/batch.json.gz
  train    one update in a fresh process                                      -> step_k/adapter_out/ = v(k+1)

usage: uv run python -m training.rl.loop --config training/configs/rl_e2b_v1.yaml [--set k=v ...] [--max-steps N]
Launch detached under tools/run_with_watchdog.py (CLAUDE.md "Long runs"); stop gracefully: touch <run_dir>/STOP.

The pool starts as rollout.tasks (written to <run>/pool.txt at the first prepare) and only grows. With eval.final the
final policy (step N-1's adapter_out) gets agent + eval in step_N/ after the last step.

Every phase writes its artifacts, then step_k/<phase>.done (artifact-then-mark), so a killed loop resumes at the
first missing marker. A rollout relaunched with the same run ids skips the tries already in the ledger; a try
re-run after a kill is detected in the capture and excluded (rollouts.build: "restarted").
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

from . import batch as batch_mod, config as C, gpu, publish, reward, rollout, rollouts, sampler, think_cap

PHASES = ("agent", "eval", "scan", "rollout", "batch", "train")


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())


class Loop:
    def __init__(self, cfg: C.RLConfig, log=print, impl: dict | None = None):
        self.cfg, self.log = cfg, log
        self.dir = cfg.run_dir
        self.ledger = self.dir / "ledger.jsonl"
        self.impl = {p: getattr(self, f"_{p}") for p in PHASES}
        self.impl.update(impl or {})
        self._tok = None
        self._tokenizer = None

    # ------------------------------------------------------------------ paths
    def step_dir(self, k: int) -> Path:
        return self.dir / f"step_{k:04d}"

    def policy_in(self, k: int) -> Path:
        return C.ROOT / self.cfg.init_adapter if k == 0 else self.step_dir(k - 1) / "adapter_out"

    def optim_in(self, k: int) -> Path | None:
        p = self.step_dir(k - 1) / "optim.pt"
        return p if k > 0 and p.exists() else None

    def eval_due(self, k: int) -> bool:
        return bool(self.cfg.eval.every) and k % self.cfg.eval.every == 0

    def scan_due(self, k: int) -> bool:
        return bool(self.cfg.scan.every) and k > 0 and k % self.cfg.scan.every == 0

    @property
    def pool_file(self) -> Path:
        return self.dir / "pool.txt"

    def pool(self) -> list[str]:
        return self.pool_file.read_text().split()

    # ------------------------------------------------------------------ driver
    def prepare(self, force: bool = False):
        self.dir.mkdir(parents=True, exist_ok=True)
        saved = self.dir / "config.yaml"
        now = yaml.safe_dump(self.cfg.to_dict(), sort_keys=True)
        if saved.exists() and saved.read_text() != now and not force:
            raise SystemExit(f"{saved} differs from this config; resume with the same config or pass --force")
        saved.write_text(now)
        if not self.pool_file.exists():
            ids = rollout.task_ids(self.cfg.rollout.tasks)
            rollout.check_train_only(ids)
            self.pool_file.write_text("\n".join(ids) + "\n")

    def run(self, max_steps: int | None = None) -> int:
        done = 0
        for k in range(self.cfg.steps):
            sd = self.step_dir(k)
            if (sd / "done").exists():
                continue
            if (self.dir / "STOP").exists():
                self.log(f"STOP file found before step {k}")
                break
            if max_steps is not None and done >= max_steps:
                break
            self.run_step(k)
            done += 1
        last = self.cfg.steps
        if self.cfg.eval.final and (self.step_dir(last - 1) / "done").exists() \
                and not (self.step_dir(last) / "done").exists() and not (self.dir / "STOP").exists():
            self.run_step(last, phases=("agent", "eval"), final=True)   # test the final policy
        return done

    def run_step(self, k: int, phases=PHASES, final: bool = False):
        sd = self.step_dir(k)
        sd.mkdir(parents=True, exist_ok=True)
        summary = {"step": k, **({"final": True} if final else {})}
        for phase in phases:
            if phase == "eval" and not (final or self.eval_due(k)):
                continue
            if phase == "scan" and not self.scan_due(k):
                continue
            marker = sd / f"{phase}.done"
            if marker.exists():
                summary[phase] = json.loads(marker.read_text())
                continue
            self.log(f"STEP {k} PHASE {phase} start {utc()}")
            t0 = time.time()
            out = self.impl[phase](k, sd) or {}
            out["seconds"] = round(time.time() - t0, 1)
            marker.write_text(json.dumps(out))       # artifact first (inside the phase), then the mark
            summary[phase] = out
            self.log(f"STEP {k} PHASE {phase} done {json.dumps(out)[:300]}")
        with open(self.dir / "metrics.jsonl", "a") as fh:
            fh.write(json.dumps({"utc": utc(), **summary}) + "\n")
        (sd / "done").write_text(utc())
        self._prune(k)
        self._wandb(k, summary)

    # ------------------------------------------------------------------ phases
    def _agent(self, k, sd):
        sha = publish.make_agent(C.ROOT / self.cfg.base_agent, self.policy_in(k), sd / "agent")
        return {"policy_sha": sha, "policy_in": str(self.policy_in(k))}

    def _policy_sha(self, sd) -> str:
        return json.loads((sd / "agent.done").read_text())["policy_sha"]

    def _rollout_tasks(self, prefix, sd, ids, tries, label, extra_env=None, train_rollout=False):
        gpu.wait_free(self.cfg.rollout.need_gpu_mb, log=self.log)
        return rollout.run(self.cfg, sd / "agent", prefix, ids, tries, self.ledger, sd / f"{prefix}.tasks", label,
                           extra_env=extra_env, train_rollout=train_rollout)

    def _stalls(self, prefix) -> int:
        """Tool calls the patched parser had to rescue (kits/swe-agent/serve/patch_gemma4_parser.py): each would hang
        the scorer's vLLM 0.19.1. The drift check while RL runs without a KL penalty (user, 2026-10-29)."""
        log = C.ROOT / "runs" / "logs" / f"serve_{prefix}.log"
        n = log.read_text(errors="replace").count("GEMMA4_PARSER_STALL") if log.exists() else 0
        if n:
            self.log(f"PARSER_STALL_ALERT {prefix}: {n} malformed tool call(s) that would hang the Kaggle scorer")
        return n

    def _scored(self, run_ids) -> tuple[list[dict], list]:
        rows = rollouts.read_ledger(self.ledger, set(run_ids))
        return rows, [reward.classify(r) for r in rows]

    def _eval(self, k, sd):
        ev, name = self.cfg.eval, self.cfg.name
        kenv = {"TASKS_JSONL": str(C.ROOT / ev.kaggle_jsonl)} if ev.kaggle_jsonl else None   # repaired issue text
        parts = [("kaggle", f"rl_{name}_e{k:04d}", rollout.task_ids(ev.tasks), kenv)]
        if ev.outside_tasks:
            parts.append(("outside", f"rl_{name}_f{k:04d}", rollout.task_ids(ev.outside_tasks), rollout.outside_env(ev)))
        out, tot = {}, {"tries": 0, "expected": 0, "excluded": 0, "solved_in_clock": 0, "solved_at_cut": 0, "cut": 0,
                        "parser_stalls": 0}
        for part, prefix, ids, env in parts:
            rr = self._rollout_tasks(prefix, sd, ids, ev.tries, f"rl={name} step={k} eval={part}", env)
            rows, oc = self._scored(rr.run_ids)
            ok = [o for o in oc if not o.excluded]
            d = {"tasks": len(ids), "tries": len(rows), "expected": rr.expected, "excluded": len(rows) - len(ok),
                 "solved_in_clock": sum(o.reward for o in ok),
                 # the same tries as Kaggle grades a cut one: on the patch it had at the cut (reward.py, at_cut)
                 "solved_at_cut": sum(reward.classify(r, "at_cut").reward for r, o in zip(rows, oc) if not o.excluded),
                 "cut": sum(o.kind == "cut" for o in oc),
                 "rate": round(sum(o.reward for o in ok) / len(ok), 4) if ok else None,
                 "parser_stalls": self._stalls(prefix), "run_ids": rr.run_ids}
            out[part] = d
            for key in tot:
                tot[key] += d[key]
        n_ok = tot["tries"] - tot["excluded"]
        return {**tot, "rate": round(tot["solved_in_clock"] / n_ok, 4) if n_ok else None, "parts": out}

    def _scan(self, k, sd):
        base = sd / "scan_pool_before.txt"            # the pool this scan started from (stable across a resume)
        if not base.exists():
            base.write_text("\n".join(self.pool()) + "\n")
        pool = base.read_text().split()
        cand = [t for t in rollout.task_ids(self.cfg.scan.tasks) if t not in set(pool)]
        rollout.check_train_only(cand)
        if not cand:
            return {"candidates": 0, "added": [], "pool_size": len(pool)}
        rr = self._rollout_tasks(f"rl_{self.cfg.name}_c{k:04d}", sd, cand, self.cfg.scan.tries,
                                 f"rl={self.cfg.name} step={k} scan")
        rows, oc = self._scored(rr.run_ids)
        added = sorted({r["id"] for r, o in zip(rows, oc) if not o.excluded and o.reward} - set(pool))
        new = pool + added
        (sd / "pool_after_scan.txt").write_text("\n".join(new) + "\n")
        self.pool_file.write_text("\n".join(new) + "\n")
        return {"candidates": len(cand), "tries": len(rows), "expected": rr.expected,
                "excluded": sum(o.excluded for o in oc), "solved_in_clock": sum(bool(o.reward) for o in oc),
                "added": added, "pool_size": len(new), "parser_stalls": self._stalls(rr.prefix), "run_ids": rr.run_ids}

    def _rollout(self, k, sd):
        ids = self.pool()
        rollout.check_train_only(ids)
        if self.cfg.sampling.groups:
            return self._sampled_rollout(k, sd, ids)
        rr = self._rollout_tasks(f"rl_{self.cfg.name}_s{k:04d}", sd, ids, self.cfg.rollout.tries,
                                 f"rl={self.cfg.name} step={k}", train_rollout=True)
        n = rollout.ledger_count(self.ledger, rr.run_ids)
        if n == 0:
            raise RuntimeError(f"step {k}: rollout produced no ledger rows (see runs/logs/serve_{rr.prefix}.log)")
        return {"parser_stalls": self._stalls(rr.prefix), "run_ids": rr.run_ids, "capture": str(rr.capture), "rows": n,
                "expected": rr.expected, "pool_size": len(ids)}

    def _sampled_rollout(self, k, sd, ids):
        gpu.wait_free(self.cfg.rollout.need_gpu_mb, log=self.log)
        prefix = f"rl_{self.cfg.name}_s{k:04d}"
        res = sampler.run(self.cfg, sd / "agent", prefix, sd, self.ledger, f"rl={self.cfg.name} step={k}", ids, k,
                          log=self.log)
        rr = res.pop("rr")
        if k + 1 < self.cfg.steps:
            sampler.start_next_prefetch(self.cfg, k + 1, log=self.log)
        n = rollout.ledger_count(self.ledger, rr.run_ids)
        if n == 0:
            raise RuntimeError(f"step {k}: rollout produced no ledger rows (see runs/logs/serve_{prefix}.log)")
        return {"parser_stalls": self._stalls(prefix), "run_ids": rr.run_ids, "capture": str(rr.capture), "rows": n,
                "expected": rr.expected, "pool_size": len(ids), "kept_groups": len(res["kept"]),
                "lanes": res["lanes"], "starved_seconds": res["starved_seconds"], "prefetch": res["prefetch"]}

    def _batch(self, k, sd):
        r = json.loads((sd / "rollout.done").read_text())
        cap, stats = rollouts.read_capture(r["capture"])
        rows = rollouts.read_ledger(self.ledger, set(r["run_ids"]))
        if (sd / "sampled.json").exists():           # dynamic sampling: only the kept (mixed) groups are trained
            kept = set(json.loads((sd / "sampled.json").read_text())["kept"])
            rows = [x for x in rows if x["id"] in kept]
            cap = {rid: c for rid, c in cap.items() if rid.split("/", 1)[1] in kept}
        nl, ch = self.tokenizer_ids()                 # loads self._tokenizer (turn mode needs it in build)
        want = self._check_agent_sampling(sd)
        ro = rollouts.build(rows, cap, self._policy_sha(sd), capture_stats=stats,
                            nudge_penalty=self.cfg.rollout.nudge_penalty, root=C.ROOT,
                            nudge_mode=self.cfg.rollout.nudge_mode,
                            tool_call_id=self._tokenizer.convert_tokens_to_ids("<|tool_call>"),
                            decode=self._tokenizer.decode, sampling=want,
                            strict_sampling=self.cfg.model.score_support == "topk_topp",
                            think_cap=self._think_cap())
        if stats.get("sampling_mismatch_dropped"):
            self.log(f"BATCH step {k}: {stats['sampling_mismatch_dropped']} call(s) sampled with other params than "
                     f"{want} dropped")
        b = batch_mod.make(ro, self.cfg.algo, self.cfg.model.max_train_tokens, self._policy_sha(sd), nl, ch,
                           self.cfg.model.newline_runs, batch_mod.join_rules(self._tokenizer, self.cfg.model),
                           logprobs_mode=self._logprobs_mode(k, sd))
        with gzip.open(sd / "batch.json.gz", "wt") as fh:
            json.dump(b.to_dict(), fh)
        extra = {}
        if (sd / "sampled.json").exists():           # the sampler judged "mixed" before the batch's exclusions
            lost = len(kept) - b.stats.get("mixed_groups", 0)
            if lost > 0:
                self.log(f"BATCH step {k}: {lost} of {len(kept)} kept groups are not mixed after exclusions")
            extra["kept_unmixed"] = max(lost, 0)
        return {**b.stats, "n_tries": b.n_tries, "n_tokens": b.n_tokens, "capture_calls": stats["calls"],
                "summary_calls_dropped": stats.get("summary", 0),
                "sampling_mismatch_dropped": stats.get("sampling_mismatch_dropped", 0), **extra}

    def _think_cap(self):
        """The rollout section's thinking-cap knobs as a think_cap.ThinkCap (None when off; needs self._tokenizer)."""
        r = self.cfg.rollout
        if not r.think_cap_on:
            return None
        ids = [self._tokenizer.convert_tokens_to_ids(t) for t in ("<|channel>", "<channel|>")]
        if any(i is None or i == self._tokenizer.unk_token_id for i in ids):
            raise ValueError(f"tokenizer lacks the thought delimiters: {ids}")
        return think_cap.ThinkCap(per_call=r.think_cap_penalty, ramp_start=r.think_cap_ramp_start,
                                  budget=r.think_cap_budget, try_max=r.think_cap_try_max,
                                  mask_forced=r.mask_forced_think_close, open_id=ids[0], close_id=ids[1])

    def _check_agent_sampling(self, sd) -> dict:
        """The step's agent (sd/agent, made by publish.make_agent) is what the server sampled with; the trainer reads
        the base agent's sampling.yaml (cfg.temperature / top_k / top_p). Raise if the two differ; -> the params."""
        want, served = self.cfg.sampling_params(), self.cfg.sampling_params(sd / "agent")
        if served != want:
            raise RuntimeError(f"step sampling.yaml {sd / 'agent'} has {served}, the trainer reads {want} from "
                               f"{self.cfg.base_agent}: the step was rolled out with other sampling params")
        return want

    def _train(self, k, sd):
        b = json.loads((sd / "batch.done").read_text())
        out = sd / "adapter_out"
        if not b.get("segments"):                      # nothing to learn this step: the policy carries over
            shutil.rmtree(out, ignore_errors=True)
            out.mkdir()
            for f in publish.ADAPTER_FILES:
                shutil.copy2(self.policy_in(k) / f, out / f)
            if self.optim_in(k):
                shutil.copy2(self.optim_in(k), sd / "optim.pt")
            return {"skipped": "no_signal", "adapter_out": publish.sha16(out / "adapter_model.safetensors")}
        gpu.wait_free(self.cfg.rollout.need_gpu_mb, log=self.log)
        n = self.cfg.trainer.num_processes      # > 1: one process per GPU under torchrun (training/rl/dist.py)
        launch = ([sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n}"] if n > 1
                  else [sys.executable])
        cmd = launch + ["-m", "training.rl.train_step", "--config", str(self.dir / "config.yaml"),
                        "--step-dir", str(sd), "--adapter-in", str(self.policy_in(k)), "--step", str(k)]
        if self.optim_in(k):
            cmd += ["--optim-in", str(self.optim_in(k))]
        # train_step prints nothing between model load and TRAIN_DONE (41 min at step 0); a heartbeat keeps the run's
        # watchdog (idle limit 60 min) from killing a healthy step, as it did at step 1 of rl_e2b_v2 (2026-10-29)
        proc, t0 = subprocess.Popen(cmd, cwd=C.ROOT), time.time()
        beat = t0 + 300
        while proc.poll() is None:
            time.sleep(5)
            if time.time() >= beat:
                self.log(f"TRAIN step {k} running {int(time.time() - t0)} s")
                beat += 300
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, cmd)
        m = json.loads((sd / "train_metrics.json").read_text())
        return {k2: v for k2, v in m.items() if k2 != "epochs"} | {"epoch0": m["epochs"][0]}

    # ------------------------------------------------------------------ helpers
    def _logprobs_mode(self, k, sd) -> str:
        """What the step's old_logp mean, from what was served: sd/rollout_server.json (sampler.run records the CMD
        line its server start appended to the serve log); without it (steps rolled out before 2026-11-03, or the
        non-sampled path, whose hist.sh truncates its serve log) every CMD line of runs/logs/serve_<prefix>.log;
        the config's mode when neither has one (then logged)."""
        want = self.cfg.logprobs_mode
        rec = sd / rollout.SERVER_RECORD
        if rec.exists():
            served, src = json.loads(rec.read_text())["logprobs_mode"], str(rec)
        else:
            slog = C.ROOT / "runs" / "logs" / f"serve_rl_{self.cfg.name}_s{k:04d}.log"
            served, src = rollout.served_logprobs_mode(slog), str(slog)
        if served is None:
            self.log(f"BATCH step {k}: no server CMD line in {src}; logprobs_mode taken from config: {want}")
            return want
        if served != want:
            raise RuntimeError(f"step {k}: the rollout server ran with {served} ({src}), the config asks for {want} "
                               f"(model.score_support {self.cfg.model.score_support}); roll the step out again "
                               f"(remove {sd / 'rollout.done'})")
        return served

    def tokenizer_ids(self):
        if self._tok is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(C.ROOT / self.cfg.model.model_dir)
            self._tok = batch_mod.tokenizer_ids(self._tokenizer)
        return self._tok

    def _prune(self, k):
        """Keep the adapters (every policy is a checkpoint); drop what only the next step needed."""
        shutil.rmtree(self.step_dir(k) / "agent" / "adapters", ignore_errors=True)   # = step k-1's adapter_out
        if k > 0:
            (self.step_dir(k - 1) / "optim.pt").unlink(missing_ok=True)

    def _wandb(self, k, summary):
        if not self.cfg.wandb:
            return
        try:
            import wandb
            if wandb.run is None:
                wandb.init(entity=self.cfg.wandb["entity"], project=self.cfg.wandb["project"], name=self.cfg.name,
                           config=self.cfg.to_dict(), resume="allow", id=f"rl_{self.cfg.name}")
            flat = {}
            for ph, d in summary.items():
                if isinstance(d, dict):
                    for key, v in d.items():
                        if isinstance(v, (int, float)):
                            flat[f"{ph}/{key}"] = v
                        elif isinstance(v, dict):
                            flat.update({f"{ph}/{key}/{a}": b for a, b in v.items() if isinstance(b, (int, float))})
            wandb.log(flat, step=k)
        except Exception as exc:                     # metrics.jsonl is the record; W&B is a view
            self.log(f"WANDB_ERROR {type(exc).__name__}: {exc}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--force", action="store_true", help="resume although the config changed")
    a = ap.parse_args(argv)
    cfg = C.load(a.config, a.set)
    lp = Loop(cfg, log=lambda s: print(s, flush=True))
    lp.prepare(force=a.force)
    print(f"RL_START {cfg.name} {utc()} run_dir={cfg.run_dir}", flush=True)
    with gpu.hold(cfg.gpu_hold):
        n = lp.run(a.max_steps)
    print(f"RL_DONE {cfg.name} steps_run={n} {utc()}", flush=True)


if __name__ == "__main__":
    main()
