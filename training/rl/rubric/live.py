"""The rubric inside an RL run: the score of one failed try, asked from the judge right after the try's verifier.

The agent loop (training/verl_ext/agent_loop.py) calls `Judge.score(folder)` for every try that did not pass, when
ext.reward.rubric_size > 0. The answer is written to <try folder>/rubric.json and read back from there on a second
call, so a resumed run asks nothing twice. What the trainer does with the score (only groups where no try passed,
size x score added to the reward) is in training/verl_ext/ops/advantage.py rubric_rewards.

A try's result:
  score      0 to 1 (check_score.score), 0.0 for an empty patch; None when the try could not be scored
  ok         False when it could not be scored: no to-do list for the task, or every one of the judge's `attempts`
             calls failed (the call itself, after the client's own retries, or a reply that failed the form
             checks: not JSON, a list line not answered). The trainer then leaves the try's whole group without
             the rubric, so one missing score never makes a try look worst.
  attempts   the calls made (1 unless one failed); `failed` lists why each earlier call did not count
  diff_id    a number from the diff's hash: tries with the same diff share their best score (flaky tests)
Evidence that is not found in the diff is counted (`form`) but does not void the answer: 4 of 593 replies on the
replayed steps, 2026-11-20.

One call has 180 s (measured 2026-11-20: p50 9.5 s, p99 38 s, slowest 172 s at 24 calls in parallel). A try gets up
to 3 calls, each with its own 180 s, so a dropped connection or one malformed reply does not cost its group the rubric.
The judge's config is run_model.py's (neon_low_schema.yaml: Gemini 4 Neon, thinking level low, JSON schema). Its
key comes from the env var the config names. Train tasks only: the judge reads the task's reference fix.
"""
from __future__ import annotations

import glob
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_score  # noqa: E402
import score_requests  # noqa: E402
import try_facts  # noqa: E402
from check_todo import parse  # noqa: E402

NOTE = "rubric.json"


def diff_id(diff: str) -> float:
    """The diff's hash as a float that holds it exactly (52 bits): verl carries a try's extra info as numbers."""
    return float(int(hashlib.sha256(diff.encode()).hexdigest()[:13], 16))


MODES = ("legacy", "genuine")


def dirty_reason(facts: dict, max_calls: int | None = None) -> str | None:
    """Clean gate for genuine-progress rubric mode: returns why a try gets 0.0 without calling the LLM judge, or None
    when the try is clean (non-empty, loads, p2p 100% intact, did not hit call_stop, and within max_calls)."""
    if facts.get("empty"):
        return "empty patch"
    if facts.get("load_fail"):
        return "load_fail"
    p2p_total = facts.get("p2p_total") or 0
    p2p_pass = facts.get("p2p_pass") or 0
    if p2p_total > 0 and p2p_pass < p2p_total:
        return "p2p_broken"
    if facts.get("call_stop"):
        return "call_stop"
    if max_calls is not None and (facts.get("tool_calls") or 0) > max_calls:
        return "over_calls"
    return None


class Judge:
    def __init__(self, lists_path: str | Path, config_path: str | Path, model=None, deadline_s: float = 180.0,
                 attempts: int = 3, mode: str = "legacy", max_calls: int | None = None):
        if mode not in MODES:
            raise ValueError(f"rubric mode {mode!r}: one of {MODES}")
        self.mode, self.max_calls = mode, max_calls
        self.lists, self.unread = {}, []
        for r in map(json.loads, open(lists_path)):
            try:
                self.lists[r["id"]] = parse(r["text"])
            except ValueError:                                   # an error row or a reply that is not JSON
                self.unread.append(r["id"])
        self.cfg = yaml.safe_load(open(config_path))
        if model is None:                    # the teacher's client (kits/swe-agent/teacher); tests pass a fake
            import run_model
            model = run_model.make_model(self.cfg)
        self.model = model
        self.system = score_requests.PROMPT.read_text()
        self.pool = ThreadPoolExecutor(self.cfg.get("concurrency", 8))      # the agent loop's judge calls run here
        self.deadline_s, self.attempts = deadline_s, attempts

    def ping(self) -> None:
        """One tiny call; raises when the judge cannot be reached (wrong key, no route)."""
        self.model.complete([{"role": "user", "content": "Reply with the word ok."}], json_mode=False, thinking=False,
                            temperature=self.cfg["temperature"], max_tokens=self.cfg["max_tokens"],
                            deadline=time.time() + 120)

    def score(self, folder: str | Path) -> dict:
        """The rubric result of the failed try in `folder` (see the module text); cached in its rubric.json."""
        note = Path(folder) / NOTE
        if note.exists():
            old = json.loads(note.read_text())
            if old.get("ok"):
                return old
        try:
            out = self._score(str(folder))
        except Exception as e:                                   # a folder that cannot be read: unscored, no raise
            return {"task": None, "score": None, "ok": False, "diff_id": 0.0,
                    "why": f"try folder not readable: {type(e).__name__}: {e}"[:300]}
        note.write_text(json.dumps(out) + "\n")
        return out

    def _score(self, d: str) -> dict:
        f = try_facts.score_facts(d)
        pf = glob.glob(f"{d}/patches/*.diff")
        diff = open(pf[0], errors="replace").read() if pf else ""
        out = {"task": f["task"], "score": None, "ok": False, "diff_id": diff_id(diff), "facts": f}
        if self.mode == "genuine":
            reason = dirty_reason(f, self.max_calls)
            if reason is not None:
                return {**out, "score": 0.0, "ok": True, "why": reason}
        elif f["empty"]:
            return {**out, "score": 0.0, "ok": True, "why": "empty patch"}
        target = f["f2p_pass"] / f["f2p_total"] if f["f2p_total"] else 0.0
        todo = self.lists.get(f["task"])
        if todo is None:
            if self.mode == "genuine":
                # Graceful F2P-only fallback when extending onto tasks without Opus to-do lists (already clean-gated).
                return {**out, "score": target, "ok": True, "why": "f2p_only_no_todo"}
            return {**out, "why": "no to-do list for this task"}
        task = json.loads(open(f"{d}/task.jsonl").readline())
        user = score_requests.task_block(task, todo) + score_requests.attempt_block(
            diff, score_requests.test_result(d, f))
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": user}]
        req, t0, failed = {"diff": diff, "lines": [[ln["id"], ln["kind"]] for ln in todo["lines"]]}, time.time(), []
        for _ in range(self.attempts):
            try:
                r = self.model.complete(messages, json_mode=False, thinking=False, temperature=self.cfg["temperature"],
                                        max_tokens=self.cfg["max_tokens"], deadline=time.time() + self.deadline_s)
            except Exception as e:                               # the client has retried within the deadline
                failed.append(f"judge call failed: {type(e).__name__}: {e}"[:300])
                continue
            out.update(text=r["text"], usage=r.get("usage"))
            problems, ans = check_score.read(req, r["text"] or "")
            if ans is not None and not [p for p in problems if not p.startswith("evidence")]:
                break
            failed.append("reply failed the form checks: " + "; ".join(problems)[:200])
        else:
            return {**out, "why": failed[-1], "failed": failed, "attempts": len(failed),
                    "seconds": round(time.time() - t0, 1)}
        out.update(attempts=len(failed) + 1, failed=failed, seconds=round(time.time() - t0, 1))
        old = f["p2p_pass"] / f["p2p_total"] if f["p2p_total"] else 1.0
        kept = 0.0 if f["load_fail"] else min(ans["keep"], old)
        sc = (check_score.genuine_score(ans["add"], target, kept) if self.mode == "genuine"
              else check_score.score(f["place_file"], ans["place"], ans["add"], target, kept))
        return {**out, "ok": True, "score": sc,
                "place": ans["place"], "add": ans["add"], "keep": ans["keep"], "form": problems}
