"""Self-trace SFT data: E2B's OWN passing traces (rejection-sampling fine-tuning / STaR), packed like every other SFT
set (sft_data.pack format: {"text", "spans", "n_tokens"}), for training/sft_train.py.

usage (via training/sft_teacher.py, the one SFT-data CLI):
  uv run training/sft_teacher.py self --out runs/sft/self_e2b_v1 [--val-tasks 10 --val-seed 0]
      [--per-task K] [--max-calls N] [--max-kaggle-s S] [--difficulty 1 2] [--max-per-repo M] [--tasks-file F]
      [--sources screen rl_step0 [rl_policy]] [--loss-on all|action] [--max-bad-calls 0] [--max-repeated 2]
      [--mixed-only] [--weight none|per_task] [--no-dedupe] [--ledger L [--hints H]]
      [--extra-ledgers L ...] [--sources ... adapter --adapters DIR|SHA ...]
  # Recipe B (pass@k sharpening): every distinct passing try of tasks with mixed outcomes, each task weighted once
  uv run training/sft_teacher.py self --out runs/sft/rest_v1 --mixed-only --per-task 0 --weight per_task \
      --val-tasks 10 --val-seed 0
  # Recipe A (hinted self-solves, after runs/sft_research/hint_sample.sh): the hint removed before rendering
  uv run training/sft_teacher.py self --out runs/sft/hint_v1_files --ledger runs/hint_v1/ledger.jsonl \
      --hints data/outside/hint_v1/hints.jsonl --per-task 0 --val-tasks 10 --val-seed 0
  uv run training/sft_teacher.py mix --out runs/sft/mix_v1 --inputs runs/sft/teacher_findings:300 runs/sft/self_e2b_v1
      (DIR[:CAP]: at most CAP tasks from that set; overlapping tasks are kept from the first input only)

Pool (hard guards, asserted on the chosen set: never a test task, never a test repo):
- train_v3 rows only (data/outside/train_v3/train_v3.ids; tasks/train_v3.csv gives the task = base_id, difficulty,
  repo). A task's issue row and its `_pr` row are one task. Not a tasks/test_v4.csv id or repo, and
  training/rl/sampler.check_outside_train_only (no data/outside/test_v*/*.ids task or repo, no holdout-like repo).
- results/outside_task_runs.jsonl plus runs/rl/*/ledger.jsonl; a try counts when resolved_kaggle (tests pass inside the
  Kaggle clock) and its trace + the run's captured vLLM requests (requests.jsonl.gz) are on disk.
- Sources (--sources, by the POLICY that sampled the try):
    screen     base E2B outside screens: no adapter, or the zero adapter of agents/rl_start_e2b_zero (p1v2_*)
    rl_step0   RL step-0 rollouts (runs/rl/*/ledger.jsonl, note `step=0`): sampled from runs/rl/base_init (zero B)
    rl_policy  RL-trained adapters (RL steps > 0, screen_rl `policy=runs/rl/...`): opt-in, NOT base E2B
    e4b        base E4B tries (no adapter; 2026-11-09, same-family teacher for E2B: identical tokenizer and chat
               template, arXiv 2502.12143 "small models learn better from closer teachers"). Opt-in, NOT E2B.
    adapter    an adapter policy sampled by stream_screen.py --adapter (ReST-EM round 2, 2026-11-07): rows with
               settings.adapter_sha + served_adapter (run_tasks.py POLICY_ADAPTER). Opt-in, NOT base E2B; counts only
               for an adapter named in --adapters (its dir, as settings.adapter records it, or its sha16); other
               adapter rows are policy adapter_unlisted. Their ledgers (e.g. runs/rest2/ledger.jsonl) are read with
               --extra-ledgers (on top of the default ledgers) or --ledger (alone).
  default: screen rl_step0 (both are base E2B; their adapters were checked all-zero 2026-11-06).
  Teacher tries (run_id teach_*) are never used: their replies came from the teacher model.
- Per task: the passing try with the fewest tool calls (tie: lowest kaggle_s, then run_id); --per-task K keeps up to
  K distinct tries; a try that fails a later check (join, leaked markers) is replaced by the task's next one.
  Default drops (counted): malformed + rejected calls > --max-bad-calls (0), repeated_calls > --max-repeated (2),
  ended_with not final/submitted, a tool outside the eval agent's list, a reply whose parsed text or thought holds a
  template control token (leaked_markers: the reasoning parser missed a boundary). WARN flags
  (manifest.NARRATION / RECALL) are counted per example, never a filter.

Rendering = exactly what the eval agent (agents/rl_start_e2b_zero) is served: each example is one captured vLLM request
+ its reply, rendered by sft_build.example_of (render.GemmaCounter: the Gemma chat template, enable_thinking, tool
results as role tool, the template's own rule for which earlier thoughts stay in the context), with:
- the system message replaced by the eval agent's (prompts/system.md + ADK's `You are an agent. Your internal name is
  "<name>".`); a source whose system differs from it in anything but that name line is dropped (system_mismatch);
- the tools of every request equal to each other and named as the eval agent's agent.yaml tools, in order;
- the reply's `reasoning` (vLLM's field) passed as reasoning_content, so the target opens with the model's own thought.
The captured requests carry no try id, so a try's requests are found by the task prompt (messages[1]), split into
sessions by history continuity (a request continues a session when the session's last request is a prefix of it and
the next assistant message carries the last reply's tool-call id), and a session is used only when its call count
and its tool calls (name + arguments, in order) are exactly the trace's (else requests_mismatch; compacted tries,
whose history is rewritten by ADK's summary, never join). Token agreement with vLLM's logged usage is reported
(d_prompt is measured on the request as captured: the system swap's token difference is taken out).
Loss: --loss-on all (default: thought + action + stop token, the point of this arm) or action (sft_build's rule).
Outputs: <out>/examples.jsonl, packed.jsonl, build_summary.json (sft_build's keys), plus val_examples.jsonl + val.jsonl
with --val-tasks (sft_build.val_split: whole tasks).

Recipe B, pass@k sharpening (expert iteration / ReST-EM; docs/sft_research.md): `--mixed-only --per-task 0 --weight
per_task` keeps only tasks where the chosen sources have BOTH a passing and a failing try (training/rl/reward.classify:
1.0 / 0.0; infra and unclassifiable rows count as neither), every distinct passing try (--per-task 0 = all; a try whose
replies are identical to an earlier kept try of the task is a duplicate_trace drop), and gives each try the loss weight
1 / (tries of its task), scaled so the mean over the split's tries is 1.0 (each task counts once; the average step size
stays that of an unweighted set). Weights go to packed.jsonl as "weights" (one per span; sft_build.add_weights) and
training/sft_train.py honours them.

Recipe A, hinted self-solves (training/sft_hint.py): `--ledger runs/hint_v1/ledger.jsonl --hints
data/outside/hint_v1/hints.jsonl` reads ONLY that ledger (never results/outside_task_runs.jsonl, so hinted solves never
count as E2B solves there), maps the try copies `<id>_t<k>` to their row (run id gets the `_t<k>`), labels the base-E2B
tries source `hint`, and removes the try's hint block exactly once from the task prompt (messages[1]) of every request
before rendering. Checked per example: no hint marker anywhere in the rendered text (and asserted on every packed
sequence), the hinted render minus the stripped render is exactly the hint's tokens (tokens of the hinted task prompt
minus the stripped one; hard assert), and vLLM's served prompt count agrees (counted: hint.usage_exact). A try whose
thoughts or texts mention the hint (sft_hint.DROP_RES) is dropped; WARN_RES is counted only.
"""
from __future__ import annotations

import collections
import csv
import gzip
import json
import random
import re
import statistics
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kits" / "swe-agent" / "teacher"))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT))
import manifest  # noqa: E402
import render  # noqa: E402
import sft_build  # noqa: E402
import sft_hint  # noqa: E402

OUTSIDE_LEDGER = ROOT / "results/outside_task_runs.jsonl"
RL_LEDGERS = "runs/rl/*/ledger.jsonl"
TRAIN_IDS = ROOT / "data/outside/train_v3/train_v3.ids"
TRAIN_CSV = ROOT / "tasks/train_v3.csv"
TEST_CSV = ROOT / "tasks/test_v4.csv"
EVAL_AGENT = ROOT / "agents/rl_start_e2b_zero"
SOURCES = ("screen", "rl_step0", "rl_policy", "hint", "adapter", "e4b")
DEFAULT_SOURCES = ("screen", "rl_step0")
NAME_LINE = re.compile(r'You are an agent\. Your internal name is "[^"]*"\.')
# template control tokens that must never sit inside a parsed reply: the parser missed a channel / call boundary
# (e.g. a final `...submitted the patch.<channel|>I have fixed ...`), so the try is dropped (leaked_markers)
MARKERS = ("<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", "<|turn>", "<turn|>")


@dataclass
class SelfSelection:
    sources: list = field(default_factory=lambda: list(DEFAULT_SOURCES))
    per_task: int = 1
    max_calls: int | None = None
    max_kaggle_s: float | None = None
    difficulty: list | None = None
    max_per_repo: int | None = None
    tasks: list | None = None
    max_bad_calls: int = 0          # malformed + rejected calls
    max_repeated: int = 2
    # runs whose model path held "gemma4" (formab_*): ADK sent tool results as role tool_responses, which vLLM
    # rendered 2 tokens longer than role tool; the text here is rendered as the eval agent's role tool either way
    drop_tool_responses_role: bool = False
    agent: str = str(EVAL_AGENT.relative_to(ROOT))
    ledger: str | None = None       # read only this ledger (Recipe A: the hinted tries' own ledger)
    hints: str | None = None        # sft_hint hints.jsonl: strip each try's hint block (Recipe A)
    mixed_only: bool = False        # only tasks with a passing AND a failing try of the sources (Recipe B)
    weight: str = "none"            # none | per_task: loss weight 1/(tries of the task), mean 1 (Recipe B)
    dedupe: bool = True             # drop a try whose replies equal an earlier kept try of the task
    extra_ledgers: list | None = None   # ledgers read on top of the default ones (e.g. runs/rest2/ledger.jsonl)
    adapters: list | None = None        # source adapter: the adapter policies that count (dir or sha16)


# ----------------------------------------------------------------------------- pool
def train_rows() -> dict:
    """train_v3 row id -> its tasks/train_v3.csv row (base_id, repo, difficulty, ...)."""
    ids = set(TRAIN_IDS.read_text().split())
    rows = {r["id"]: r for r in csv.DictReader(open(TRAIN_CSV))}
    assert ids == set(rows), "train_v3.ids and tasks/train_v3.csv disagree"
    return rows


def assert_train_only(ids, rows: dict):
    """Hard guard: no test_v4 task or repo, no outside test task or repo (sampler's own check)."""
    from training.rl import sampler   # read-only import: the RL sampler's train-only guard
    test = list(csv.DictReader(open(TEST_CSV)))
    test_ids = {r["id"] for r in test}
    test_repos = {r["repo"].lower() for r in test}
    ids = sorted(ids)
    assert all(t in rows for t in ids), "a chosen row is not in train_v3"
    bad = [t for t in ids if t in test_ids or rows[t]["base_id"] in test_ids]
    assert not bad, f"test_v4 task(s) chosen: {bad[:3]}"
    bad = [t for t in ids if rows[t]["repo"].lower() in test_repos]
    assert not bad, f"task(s) of a test_v4 repo chosen: {bad[:3]}"
    sampler.check_outside_train_only(ids)


def policy_of(r: dict, ledger: str) -> str:
    """screen | rl_step0 | rl_policy | teacher | other_model | unknown: which policy sampled this try."""
    s = r.get("settings") or {}
    note = str(s.get("note") or "")
    if str(r.get("run_id", "")).startswith("teach_"):
        return "teacher"
    # another student model (runs/rl/e4b_v8: its step 0 is base E4B, not E2B; found 2026-11-07): never a base-E2B try
    if s.get("model") and "e2b" not in Path(str(s["model"])).name.lower():
        # source e4b (2026-11-09, same-family teacher: E4B shares E2B's tokenizer + chat template): base E4B only
        # (no adapter), opt-in; RL-trained E4B tries stay other_model
        if "e4b" in Path(str(s["model"])).name.lower() and not s.get("adapter") and not s.get("adapter_sha"):
            return "e4b"
        return "other_model"
    # an adapter policy served by stream_screen.py --adapter (run_tasks.py POLICY_ADAPTER): never base E2B, whatever
    # the note says
    if s.get("adapter_sha") and s.get("served_adapter"):
        return "adapter"
    if ledger == "rl":
        m = re.search(r"\bstep=(\d+)", note)
        return "rl_step0" if m and int(m.group(1)) == 0 else "rl_policy"
    if not s.get("adapter"):
        return "screen"
    if "base=rl_start_e2b_zero" in note or "agents/rl_start_e2b_zero" in note:
        return "screen"
    if "policy=runs/rl/" in note:
        return "rl_policy"
    return "unknown"


def adapter_listed(r: dict, adapters) -> bool:
    """An adapter row whose policy is one of `adapters` (adapter dirs, as settings.adapter records them, or sha16s)."""
    s = r.get("settings") or {}
    want = {str(resolve(a).resolve()) for a in adapters or []} | set(adapters or [])
    return bool(s.get("adapter_sha") in want or str(resolve(str(s.get("adapter"))).resolve()) in want)


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_pool(sel: SelfSelection, ledgers=None) -> list[dict]:
    """Ledger rows (last write per (run_id, id) wins) of train_v3 rows, tagged with policy / ledger. With sel.ledger
    only that ledger is read; with sel.hints it is a hinted ledger (kind "hint": try copies <id>_t<k> -> row <id>,
    run id <run>_t<k>, base-E2B tries labelled policy "hint")."""
    if ledgers is None:
        if sel.ledger:
            ledgers = [("hint" if sel.hints else "outside", resolve(sel.ledger))]
        else:
            ledgers = [("outside", OUTSIDE_LEDGER)]
            if {"rl_step0", "rl_policy"} & set(sel.sources):
                ledgers += [("rl", p) for p in sorted(ROOT.glob(RL_LEDGERS))]
        ledgers += [("outside", resolve(p)) for p in sel.extra_ledgers or []]
    rows = train_rows()
    seen = {}
    for kind, path in ledgers:
        with open(path) as fh:
            for line in fh:
                r = json.loads(line)
                if kind == "hint":
                    rid, k = sft_hint.row_id(str(r.get("id")), rows)
                    if rid not in rows:
                        continue
                    r = dict(r, id=rid, try_id=r["id"], run_id=r["run_id"] if k == 1 else f"{r['run_id']}_t{k}")
                    pol = policy_of(r, "outside")
                    pol = "hint" if pol == "screen" else pol
                elif r.get("id") in rows:
                    pol = policy_of(r, kind)
                else:
                    continue
                if pol == "adapter" and not adapter_listed(r, sel.adapters):
                    pol = "adapter_unlisted"
                seen[(r["run_id"], r["id"])] = dict(r, policy=pol, ledger=kind)
    return list(seen.values())


def outcome(r: dict):
    """1.0 pass / 0.0 fail / None (infra, crash, or a row the RL classifier cannot read): training/rl/reward.classify."""
    from training.rl import reward   # read-only import: the RL reward's own outcome rule
    try:
        return reward.classify(r).reward
    except ValueError:
        return None


def keep_reason(r: dict, sel: SelfSelection, rows: dict, tools: set, tasks: set | None) -> str | None:
    ts = r.get("trace_stats") or {}
    row = rows[r["id"]]
    if not r.get("resolved_kaggle"):
        return "not_resolved_kaggle"
    if r["policy"] not in sel.sources:
        return "source_" + r["policy"]
    if r.get("harness_error"):
        return "harness_error"
    if ts.get("ended_with") not in ("final", "submitted"):
        return "not_ended_clean"
    if tasks is not None and r["id"] not in tasks and row["base_id"] not in tasks:
        return "not_in_tasks_file"
    if sel.difficulty and str(row.get("difficulty")) not in {str(d) for d in sel.difficulty}:
        return "difficulty"
    if sel.max_calls is not None and ts.get("tool_calls", 0) > sel.max_calls:
        return "over_max_calls"
    if sel.max_kaggle_s is not None and (r.get("kaggle_s") or 0) > sel.max_kaggle_s:
        return "over_max_kaggle_s"
    if ts.get("malformed_calls", 0) + ts.get("rejected_calls", 0) > sel.max_bad_calls:
        return "bad_calls"
    if ts.get("repeated_calls", 0) > sel.max_repeated:
        return "repeated_calls"
    if not set(ts.get("by_tool") or {}) <= tools:
        return "non_agent_tool"
    if not (r.get("trace") and resolve(r["trace"]).exists()):
        return "trace_missing"
    if not (resolve(r["trace"]).parent.parent / "requests.jsonl.gz").exists():
        return "requests_missing"
    return None


def rank(r: dict):
    return ((r.get("trace_stats") or {}).get("tool_calls", 0), r.get("kaggle_s") or 0, r["run_id"])


def select(pool: list[dict], sel: SelfSelection, tools: set):
    """Pool -> (candidates in pick order per task, drop counter). Candidates beyond per_task stay as back-ups:
    a try whose requests cannot be joined is replaced by the task's next one (join())."""
    rows = train_rows()
    tasks = set(sel.tasks) if sel.tasks is not None else None
    drops = collections.Counter()
    by_task = collections.defaultdict(list)
    for r in pool:
        why = keep_reason(r, sel, rows, tools, tasks)
        if why:
            drops[why] += 1
        else:
            by_task[rows[r["id"]]["base_id"]].append(r)
    for rs in by_task.values():
        rs.sort(key=rank)
    if sel.mixed_only:   # Recipe B: the sources' own outcomes on the task, every try in the pool (not only kept ones)
        fails = collections.Counter(rows[r["id"]]["base_id"] for r in pool
                                    if r["policy"] in sel.sources and outcome(r) == 0.0)
        for t in [t for t in by_task if not fails[t]]:
            drops["not_mixed"] += len(by_task.pop(t))
    if sel.max_per_repo:
        by_repo = collections.defaultdict(list)
        for t, rs in by_task.items():
            by_repo[rows[rs[0]["id"]]["repo"].lower()].append(t)
        for ts in by_repo.values():
            ts.sort(key=lambda t: (rank(by_task[t][0]), t))
            for t in ts[sel.max_per_repo:]:
                drops["over_max_per_repo"] += 1
                del by_task[t]
    return dict(sorted(by_task.items())), drops


# ----------------------------------------------------------------------------- eval agent
def eval_agent(agent_dir: Path) -> dict:
    """{name, tools (names, in order), system}: the system message ADK sends for this agent."""
    class Loader(yaml.SafeLoader):
        pass
    Loader.add_constructor("!include", lambda loader, node: loader.construct_scalar(node))
    cfg = yaml.load(open(agent_dir / "agent.yaml"), Loader=Loader)
    system = (agent_dir / cfg["instruction"]).read_text()
    # google.adk identity flow appends this, joined with "\n\n" (checked against runs/test_v1_base_o_s1 captures)
    system += f'\n\nYou are an agent. Your internal name is "{cfg["name"]}".'
    return {"name": cfg["name"], "tools": list(cfg["tools"]), "system": system}


def swap_system(system: str, target: str) -> str | None:
    """The eval system if `system` equals it up to ADK's agent-name line, else None."""
    return target if NAME_LINE.sub("", system) == NAME_LINE.sub("", target) else None


# ----------------------------------------------------------------------------- requests <-> trace
def args_of(a):
    if isinstance(a, str):
        try:
            return json.loads(a)
        except ValueError:
            return a
    return a


def trace_info(path: Path) -> dict:
    """The task prompt and the tool calls (name, arguments) of a trace, in order (trace call ids are the harness's
    own `call_N`, not vLLM's, so the join compares the calls themselves)."""
    steps = json.load(open(path))["steps"]
    prompt = next(s["message"] for s in steps if (s.get("extra") or {}).get("event_type") == "task_prompt")
    calls = [(c["function_name"], args_of(c["arguments"])) for s in steps for c in (s.get("tool_calls") or [])]
    return {"prompt": prompt, "calls": calls}


def reply_call_ids(row: dict) -> list:
    return [c.get("id") for c in manifest.reply_of(row).get("tool_calls") or []]


def reply_calls(row: dict) -> list:
    return [(c["function"]["name"], args_of(c["function"].get("arguments")))
            for c in manifest.reply_of(row).get("tool_calls") or []]


def sessions_of(reqs: list[dict]) -> list[list[dict]]:
    """Captured requests of ONE task prompt (any order) -> sessions (one per try), each in call order."""
    sessions = []
    for q in sorted((q for q in reqs if q.get("status") == 200), key=lambda q: q.get("utc") or 0):
        m = q["request"]["messages"]
        best = None
        if len(m) > 2:
            for s in sessions:
                last = s[-1]["request"]["messages"]
                if len(last) >= len(m) or m[:len(last)] != last:
                    continue
                nxt, want = m[len(last)], reply_call_ids(s[-1])
                if nxt.get("role") == "assistant" and [c.get("id") for c in nxt.get("tool_calls") or []] != want:
                    continue
                if best is None or len(last) > len(best[-1]["request"]["messages"]):
                    best = s
        if best is None:
            sessions.append([q])
        else:
            best.append(q)
    return sessions


USER_MARK = '"role": "user", "content": "'


def leaked(session: list[dict]) -> bool:
    """A reply holds a template control token in its parsed text or thought (MARKERS)."""
    return any(mk in (manifest.reply_of(q).get("content") or "") + manifest.thought_of(manifest.reply_of(q))
               for q in session for mk in MARKERS)


def user_prefix(line: str, n: int = 160) -> str | None:
    """Cheap pre-filter key: the first n raw (JSON-escaped, as log_proxy's json.dumps writes) characters of the first
    user message of a log line; None when not found near the start (the line is then parsed in full)."""
    i = line.find(USER_MARK, 0, 20000)
    return None if i < 0 else line[i + len(USER_MARK):i + len(USER_MARK) + n]


def join(cands: dict, sel: SelfSelection, log=print):
    """Task -> candidate tries (pick order) -> {task: [(row, session)]} with up to per_task joined tries per task."""
    infos, by_file = {}, collections.defaultdict(list)
    for t, rs in cands.items():
        for r in rs:
            info = trace_info(resolve(r["trace"]))
            infos[(r["run_id"], r["id"])] = info
            by_file[(resolve(r["trace"]).parent.parent / "requests.jsonl.gz").resolve()].append(r)
    found, stats = {}, collections.Counter()
    for k, (path, rs) in enumerate(sorted(by_file.items())):
        want = collections.defaultdict(list)
        for r in rs:
            want[json.dumps(infos[(r["run_id"], r["id"])]["prompt"])[1:161]].append(r)
        groups = collections.defaultdict(list)
        with gzip.open(path, "rt") as fh:
            for line in fh:
                key = user_prefix(line)
                if key is not None and key not in want:
                    continue
                q = json.loads(line)
                msgs = (q.get("request") or {}).get("messages") or []
                # str only: after an ADK compaction messages[1] is a list ("For context: [model] said: <summary>")
                if len(msgs) > 1 and msgs[1].get("role") == "user" and isinstance(msgs[1].get("content"), str):
                    groups[msgs[1]["content"]].append(q)
        for prompt, reqs in groups.items():
            ss, used = sessions_of(reqs), []
            for r in want.get(json.dumps(prompt)[1:161], []):
                info = infos[(r["run_id"], r["id"])]
                if info["prompt"] != prompt:
                    continue
                hit = [s for s in ss if s not in used and len(s) == r["trace_stats"]["llm_calls"]
                       and [c for q in s for c in reply_calls(q)] == info["calls"]]
                if hit:
                    used.append(hit[0])
                    found[(r["run_id"], r["id"])] = "leaked_markers" if leaked(hit[0]) else hit[0]
        log(f"  requests {k + 1}/{len(by_file)} {path.parent.name}: {len(rs)} tries")
    out, drops = {}, collections.Counter()
    for t, rs in cands.items():
        got, sigs = [], set()
        for r in rs:
            if sel.per_task and len(got) >= sel.per_task:   # per_task 0: every passing try
                break
            s = found.get((r["run_id"], r["id"]))
            if s is None:   # compacted tries: the history after the summary is a new prompt, so never one session
                drops["compacted" if r.get("kaggle_summary_calls") else "requests_mismatch"] += 1
            elif isinstance(s, str):
                drops[s] += 1
            elif sel.dedupe and session_sig(s) in sigs:
                drops["duplicate_trace"] += 1
            else:
                sigs.add(session_sig(s))
                got.append((r, s))
        if got:
            out[t] = got
    return out, drops


def session_sig(session: list[dict]) -> str:
    """Every reply of a try (thought, text, calls): two tries with the same signature train the same tokens."""
    return json.dumps([[manifest.thought_of(manifest.reply_of(q)), manifest.reply_of(q).get("content"),
                        reply_calls(q)] for q in session], sort_keys=True, default=str)


# ----------------------------------------------------------------------------- examples
def as_reply_with_thought(q: dict) -> dict:
    """The reply as the renderer reads it: vLLM logs the thought as message.reasoning (the renderer reads
    reasoning_content), and a text reply's trailing whitespace (`...patch.\n` before <turn|>) is cut, as the chat
    template cuts it when the turn comes back in the history (`text_rstripped` counts these)."""
    msg = manifest.reply_of(q)
    fix_th = msg.get("reasoning") and not msg.get("reasoning_content")
    text = msg.get("content")
    fix_text = not msg.get("tool_calls") and isinstance(text, str) and text != text.rstrip()
    if fix_th or fix_text:
        q = {**q, "response": {**q["response"], "choices": [{**q["response"]["choices"][0], "message": dict(msg)}]}}
        m = q["response"]["choices"][0]["message"]
        if fix_th:
            m["reasoning_content"] = msg["reasoning"]
        if fix_text:
            m["content"] = text.rstrip()
            m["_rstripped"] = True
    return q


def hint_of(r: dict, session: list[dict], hints: dict):
    """The one hint block of this try (hints.jsonl rows of its row id whose block is in its task prompt), or None."""
    user = session[0]["request"]["messages"][1].get("content") or ""
    got = [h for h in hints.get(r["id"], []) if h["block"] in user]
    return got[0] if len(got) == 1 else None


def make_examples(counter, joined: dict, agent: dict, loss_on="all", sel: SelfSelection | None = None,
                  hints: dict | None = None):
    """hints (Recipe A): row id -> its sft_hint hints.jsonl rows; each try's block is removed from every request's
    task prompt before rendering (see the module docstring for the checks)."""
    sel = sel or SelfSelection()
    rows = train_rows()
    stats, examples = collections.Counter(), []
    agree = {"tool": collections.Counter(), "text": collections.Counter(), "prompt": collections.Counter()}
    sys_delta, tools_ref = {}, None
    ntok = lambda t: len(counter.tok(t, add_special_tokens=False)["input_ids"])   # noqa: E731
    for task, tries in joined.items():
        for r, session in tries:
            sys0 = session[0]["request"]["messages"][0]["content"]
            new_sys = swap_system(sys0, agent["system"])
            tools = session[0]["request"].get("tools")
            if tools_ref is None:
                tools_ref = tools
                assert [t["function"]["name"] for t in tools] == agent["tools"], "tool list differs from agent.yaml"
            if new_sys is None or any(q["request"]["messages"][0]["content"] != sys0 for q in session):
                stats["rollouts_dropped_system_mismatch"] += 1
                continue
            if any(q["request"].get("tools") != tools_ref for q in session if q["request"].get("tools")):
                stats["rollouts_dropped_tools_mismatch"] += 1
                continue
            if any(m.get("role") == "tool_responses" for m in session[-1]["request"]["messages"]):
                stats["rollouts_tool_responses_role"] += 1
                if sel.drop_tool_responses_role:
                    continue
            hint = None
            if hints is not None:
                hint = hint_of(r, session, hints)
                if hint is None:
                    stats["rollouts_dropped_hint_not_found"] += 1
                    continue
                said = [manifest.thought_of(manifest.reply_of(q)) + "\n" + (manifest.reply_of(q).get("content") or "")
                        for q in session]
                drop, warn = sft_hint.thought_flags(said)
                stats.update(f"hint_warn_{w}" for w in warn)
                if drop:
                    stats["rollouts_dropped_hint_mention"] += 1
                    stats.update(f"hint_drop_{d}" for d in drop)
                    continue
            if sys0 not in sys_delta:   # tokens the system swap adds (render of the system turn alone)
                sys_delta[sys0] = (counter.count_text(counter._render({"tools": tools_ref}, [
                    {"role": "system", "content": new_sys}], False)) - counter.count_text(counter._render(
                        {"tools": tools_ref}, [{"role": "system", "content": sys0}], False)))
            rid = f"{r['run_id']}/{r['id']}"
            mine, why, h_tok = [], None, None
            for k, q in enumerate(session):
                q = as_reply_with_thought(q)
                msgs = [{**q["request"]["messages"][0], "content": new_sys}, *q["request"]["messages"][1:]]
                if hint is not None:
                    user = msgs[1]["content"]
                    try:
                        plain = sft_hint.strip_block(user, hint["block"])
                    except ValueError:
                        why = "hint_strip_failed"
                        break
                    h_tok = ntok(user) - ntok(plain)
                    hinted = counter._render(dict(q["request"], messages=msgs), msgs, True)
                    msgs = [msgs[0], {**msgs[1], "content": plain}, *msgs[2:]]
                req = dict(q["request"], messages=msgs)
                e = sft_build.example_of(counter, dict(q, request=req), "channel")
                if e["n_total"] > sft_build.MAX_TOKENS:
                    stats["dropped_too_long"] += 1
                    continue
                if hint is not None:
                    if any(m in e["context"] + e["target"] for m in sft_hint.MARKERS):
                        why = "hint_marker_left"
                        break
                    drop_n = ntok(hinted) - e["n_ctx"]
                    assert drop_n == h_tok, f"{rid} call {k}: prompt dropped {drop_n} tokens, the hint has {h_tok}"
                    stats["hint_tokens_equal_block_alone"] += h_tok == hint["block_tokens"]
                if e["d_prompt"] is not None:
                    e["d_prompt"] -= sys_delta[sys0]
                    if hint is not None:   # vLLM counted the hinted prompt: ours is shorter by the hint exactly
                        stats["hint_usage_exact" if e["d_prompt"] == -h_tok else "hint_usage_mismatch"] += 1
                        e["d_prompt"] += h_tok
                    agree["prompt"][e["d_prompt"]] += 1
                if e["d_completion"] is not None:
                    agree["tool" if e["has_call"] else "text"][e["d_completion"]] += 1
                msg = manifest.reply_of(q)
                stats["text_rstripped"] += bool(msg.get("_rstripped"))
                mine.append({
                    "run_id": r["run_id"], "task": r["id"], "model": "E2B", "call": k, "has_call": e["has_call"],
                    "context": e["context"], "target": e["target"], "n_ctx": e["n_ctx"], "n_total": e["n_total"],
                    "train": True, "fault": None, "base": task, "source": r["policy"], "rollout_id": rid,
                    "difficulty": rows[r["id"]].get("difficulty"), "kind": "step" if e["has_call"] else "final",
                    "flags": manifest.flags_of(msg), "thought_chars": len(manifest.thought_of(msg)),
                    "n_usage": e["n_usage"], "d_completion": e["d_completion"], "d_prompt": e["d_prompt"]})
                if hint is not None:
                    mine[-1].update(hint_strength=hint["strength"], hint_tokens=h_tok)
                if loss_on == "action":
                    mine[-1].update(loss_on="action", n_loss_start=e["n_ctx"] + e["n_head"],
                                    loss_text_start=e["head_chars"])
            if why:
                stats[f"rollouts_dropped_{why}"] += 1
                continue
            stats["rollouts"] += 1
            stats["examples"] += len(mine)
            examples += mine
    return examples, stats, agree


def per_task_weights(rollouts: list[tuple[str, str]]) -> dict:
    """[(rollout id, task)] -> {rollout id: weight}: 1 / (rollouts of its task), scaled to mean 1.0 over the rollouts
    (sum over a task's rollouts = R / T: every task counts the same)."""
    n = collections.Counter(t for _, t in rollouts)
    if not n:
        return {}
    scale = len(rollouts) / len(n)
    return {rid: scale / n[t] for rid, t in rollouts}


def spread_over_sequences(examples: list[dict], weights: dict) -> list[dict]:
    """examples with "weight" = the try's weight / (packed sequences of the try that carry loss). The trainer applies a
    sequence's weight to that sequence's mean loss, so a try the packer splits into 2 sequences would otherwise count
    twice (runs/sft/rest_v1: 689 tries in 699 sequences, task totals 1.914 to 3.828 instead of 1.914 each)."""
    n = collections.Counter(g[0]["rollout_id"] for g in sft_build.assign(examples) if any(e.get("train", True) for e in g))
    return [dict(e, weight=weights[e["rollout_id"]] / max(n[e["rollout_id"]], 1)) for e in examples]


# ----------------------------------------------------------------------------- build
def build(sel: SelfSelection, out: Path, loss_on="all", val_tasks=0, val_seed=0, counter=None, pool=None,
          log=print) -> dict:
    out = Path(out)
    agent = eval_agent(ROOT / sel.agent)
    counter = counter or render.GemmaCounter(sft_build.MODEL_DIR)
    pool = pool if pool is not None else load_pool(sel)
    cands, drops = select(pool, sel, set(agent["tools"]))
    log(f"self: {sum(len(v) for v in cands.values())} candidate tries over {len(cands)} tasks; joining requests")
    joined, jdrops = join(cands, sel, log)
    drops.update(jdrops)
    rows = train_rows()
    chosen = [r for tries in joined.values() for r, _ in tries]
    assert_train_only([r["id"] for r in chosen], rows)
    hints = None
    if sel.hints:
        hints = collections.defaultdict(list)
        for h in sft_hint.load_hints(resolve(sel.hints)).values():
            hints[h["id"]].append(h)
    examples, stats, agree = make_examples(counter, joined, agent, loss_on, sel, hints)
    built = {e["rollout_id"] for e in examples}
    chosen = [r for r in chosen if f"{r['run_id']}/{r['id']}" in built]
    val = sft_build.val_split(sorted({r["id"] for r in chosen}), val_tasks, val_seed)
    weights = {}
    if sel.weight == "per_task":   # Recipe B: per split, each task counts once, mean weight 1 over its tries
        for part in (False, True):
            weights.update(per_task_weights([(f"{r['run_id']}/{r['id']}", rows[r["id"]]["base_id"]) for r in chosen
                                             if (r["id"] in val) == part]))
        examples = spread_over_sequences(examples, weights)
    res = sft_build.write_split(out, examples, counter.tok, val)
    examples, packed, chk = res["train"]
    if hints is not None:   # hard check: no hint marker in any packed sequence (train or val)
        for name in ("train", "val"):
            for seq in (res[name] or ((), (), None))[1]:
                assert not any(m in seq["text"] for m in sft_hint.MARKERS), f"hint marker in a packed {name} text"
    tr_chosen = [r for r in chosen if r["id"] not in val]
    by_try = {(r["run_id"], r["id"]): r for r in tr_chosen}
    loss_of = lambda e: e["n_total"] - e.get("n_loss_start", e["n_ctx"])
    count = lambda f, rs: dict(sorted(collections.Counter(f(r) for r in rs).items()))
    med = lambda xs: statistics.median(xs) if xs else None
    flags = collections.Counter(f for e in examples for f in e["flags"])
    summary = {
        "utc": subprocess.check_output(["date", "-u", "+%Y-%m-%dT%H:%MZ"], text=True).strip(),
        "git": sft_build.git_sha(), "kind": "self", "selection": asdict(sel), "loss_on": loss_on,
        "eval_agent": {"dir": sel.agent, "name": agent["name"], "tools": agent["tools"]},
        "drops": dict(drops), "build": dict(stats),
        "tasks": len({rows[r["id"]]["base_id"] for r in tr_chosen}), "rows": len({r["id"] for r in tr_chosen}),
        "rollouts": len(tr_chosen), "examples": len(examples), "examples_trained": len(examples),
        "examples_by_kind": count(lambda e: e["kind"], examples), "loss_tokens": chk["loss_tokens"],
        "target_tokens": sum(e["n_total"] - e["n_ctx"] for e in examples),
        "tokens": sum(s["n_tokens"] for s in packed), "sequences": chk["sequences"],
        "longest_sequence": max((s["n_tokens"] for s in packed), default=0), "max_tokens": sft_build.MAX_TOKENS,
        "by_source": {"rollouts": count(lambda r: r["policy"], tr_chosen),
                      "tasks_only_from": tasks_only_from(tr_chosen, rows),
                      "loss_tokens": {s: sum(loss_of(e) for e in examples if e["source"] == s)
                                      for s in sorted({e["source"] for e in examples})}},
        "by_difficulty": {"tasks": count(lambda t: rows[t]["difficulty"],
                                         list({rows[r["id"]]["base_id"]: r["id"] for r in tr_chosen}.values())),
                          "rollouts": count(lambda r: rows[r["id"]]["difficulty"], tr_chosen)},
        "per_call": {"thought_chars_median": med([e["thought_chars"] for e in examples]),
                     "thought_chars_median_tool_calls": med([e["thought_chars"] for e in examples if e["has_call"]]),
                     "target_tokens_median": med([e["n_total"] - e["n_ctx"] for e in examples])},
        "per_trace": {"tool_calls_median": med([r["trace_stats"]["tool_calls"] for r in tr_chosen]),
                      "llm_calls_median": med([r["trace_stats"]["llm_calls"] for r in tr_chosen]),
                      "kaggle_s_median": med([r.get("kaggle_s") or 0 for r in tr_chosen]),
                      "edits_tests": sum(any(f.startswith("tests/") for f in r["trace_stats"].get("files_edited", []))
                                         for r in tr_chosen)},
        "warn_flags": {"examples_with": dict(flags),
                       "examples_with_thought": sum(e["thought_chars"] > 0 for e in examples),
                       "note": "informational only, never a filter"},
        "token_agreement": sft_build.agreement_summary(agree),
        "tries_per_task": count(lambda n: n, list(collections.Counter(rows[r["id"]]["base_id"]
                                                                      for r in tr_chosen).values())),
        "weights": None if sel.weight == "none" else {
            "kind": sel.weight, "rollout_mean": statistics.fmean([weights[k] for k in
                                                                   (f"{r['run_id']}/{r['id']}" for r in tr_chosen)]),
            "min": min(weights[f"{r['run_id']}/{r['id']}"] for r in tr_chosen),
            "max": max(weights[f"{r['run_id']}/{r['id']}"] for r in tr_chosen),
            "sequence_mean": statistics.fmean([w for s_ in packed for w in s_["weights"][:1]]),
            "weighted_loss_tokens": sum(w * (b - a) for s_ in packed for w, (a, b) in zip(s_["weights"], s_["spans"]))},
        "hint": None if hints is None else {
            "strengths": count(lambda e: e["hint_strength"], [e for e in examples if e["call"] == 0]),
            "hint_tokens_median": med([e["hint_tokens"] for e in examples if e["call"] == 0]),
            **{k: v for k, v in stats.items() if k.startswith(("hint_", "rollouts_dropped_hint"))}},
        "task_ids": sorted({r["id"] for r in tr_chosen}),
        "base_task_ids": sorted({rows[r["id"]]["base_id"] for r in tr_chosen}),
        "rollout_ids": sorted(f"{r['run_id']}/{r['id']}" for r in by_try.values()),
        **sft_build.val_block(res, val, val_seed),
    }
    (out / "build_summary.json").write_text(json.dumps(summary, indent=1))
    log(f"{out}: {summary['tasks']} tasks | {summary['rollouts']} rollouts | {summary['examples']} examples | "
        f"{summary['loss_tokens']} loss tokens | {summary['sequences']} sequences | longest "
        f"{summary['longest_sequence']} | drops {dict(drops)}"
        + (f" | val {summary['val']['tasks']} tasks, {summary['val']['sequences']} sequences" if val else ""))
    return summary


def tasks_only_from(chosen: list[dict], rows: dict) -> dict:
    """Per source: tasks no other source in this build supplies (what each source adds)."""
    by = collections.defaultdict(set)
    for r in chosen:
        by[rows[r["id"]]["base_id"]].add(r["policy"])
    return dict(sorted(collections.Counter(next(iter(s)) for s in by.values() if len(s) == 1).items()))


# ----------------------------------------------------------------------------- mix
def mix(inputs: list[str], out: Path, seed: int = 0, log=print) -> dict:
    """DIR[:CAP] packed sets -> one: per input, at most CAP tasks (drawn by random.Random(seed); all when no cap); a
    task already taken from an earlier input is skipped. val.jsonl files are concatenated whole (no cap); a val task of
    any input that is a train task of another fails the mix."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    taken, parts, n_val, val_seen = set(), [], 0, set()
    with open(out / "packed.jsonl", "w") as fp, open(out / "val.jsonl", "w") as fv:
        for spec in inputs:
            d, _, cap = spec.partition(":")
            d = Path(d)
            seqs = [json.loads(l) for l in open(d / "packed.jsonl") if l.strip()]
            mine = sorted({sft_build.base_task(s["task"]) for s in seqs} - taken)
            if cap:
                random.Random(seed).shuffle(mine)
                mine = mine[:int(cap)]
            keep = set(mine)
            rows = [s for s in seqs if sft_build.base_task(s["task"]) in keep]
            for s in rows:
                fp.write(json.dumps(s) + "\n")
            vrows = []
            if (d / "val.jsonl").exists():
                vrows = [json.loads(l) for l in open(d / "val.jsonl") if l.strip()]
                for s in vrows:
                    fv.write(json.dumps(s) + "\n")
                n_val += len(vrows)
                val_seen |= {sft_build.base_task(s["task"]) for s in vrows}
            taken |= keep
            parts.append({"input": str(d), "cap": int(cap) if cap else None, "tasks": len(keep),
                          "sequences": len(rows), "tokens": sum(s["n_tokens"] for s in rows),
                          "loss_tokens": sum(b - a for s in rows for a, b in s["spans"]),
                          "val_sequences": len(vrows)})
    val_tasks = set(val_seen)             # from the val rows written above, not only from the inputs' summaries
    for p in parts:
        sp = Path(p["input"]) / "build_summary.json"
        if sp.exists():
            val_tasks |= {sft_build.base_task(t) for t in json.load(open(sp)).get("val_task_ids") or []}
    leak = val_tasks & taken
    assert not leak, f"mix: {len(leak)} val task(s) of one input are train tasks of another, e.g. {sorted(leak)[:3]}"
    if not n_val:
        (out / "val.jsonl").unlink()
    summary = {"utc": subprocess.check_output(["date", "-u", "+%Y-%m-%dT%H:%MZ"], text=True).strip(),
               "git": sft_build.git_sha(), "kind": "mix", "inputs": parts, "tasks": len(taken),
               "sequences": sum(p["sequences"] for p in parts), "tokens": sum(p["tokens"] for p in parts),
               "loss_tokens": sum(p["loss_tokens"] for p in parts), "task_ids": sorted(taken),
               "val_task_ids": sorted(val_tasks), "val": {"sequences": n_val} if n_val else None}
    (out / "build_summary.json").write_text(json.dumps(summary, indent=1))
    log(f"{out}: {summary['tasks']} tasks | {summary['sequences']} sequences | {summary['loss_tokens']} loss tokens"
        f" | {parts}")
    return summary


# ----------------------------------------------------------------------------- CLI (sft_teacher.py self / mix)
def add_subcommands(sub):
    s = sub.add_parser("self", help="E2B's own passing traces (rejection-sampling SFT)")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--sources", nargs="+", default=None, choices=SOURCES,
                   help="policies whose tries count (default: screen rl_step0 = base E2B; rl_policy = RL adapters; "
                        "with --hints: hint)")
    s.add_argument("--per-task", type=int, default=1,
                   help="up to K distinct passing tries per task (default 1; 0 = all)")
    s.add_argument("--ledger", default=None, help="read only this ledger (e.g. runs/hint_v1/ledger.jsonl)")
    s.add_argument("--hints", default=None,
                   help="sft_hint hints.jsonl: --ledger holds hinted tries; strip each try's hint block (Recipe A)")
    s.add_argument("--mixed-only", action="store_true",
                   help="only tasks where the sources have a passing AND a failing try (Recipe B)")
    s.add_argument("--weight", default="none", choices=["none", "per_task"],
                   help="per_task: loss weight 1/(tries of the task), mean 1 (Recipe B)")
    s.add_argument("--extra-ledgers", nargs="+", default=None,
                   help="ledgers read on top of the default ones (e.g. runs/rest2/ledger.jsonl: adapter-policy tries)")
    s.add_argument("--adapters", nargs="+", default=None,
                   help="with --sources ... adapter: the adapter policies that count (adapter dir or sha16)")
    s.add_argument("--no-dedupe", dest="dedupe", action="store_false",
                   help="keep tries whose replies equal an earlier kept try of the task")
    s.add_argument("--max-calls", type=int, default=None, help="drop tries with more tool calls (off)")
    s.add_argument("--max-kaggle-s", type=float, default=None, help="drop tries over this many Kaggle-s (off)")
    s.add_argument("--difficulty", nargs="+", default=None, help="keep only these train_v3 difficulty levels")
    s.add_argument("--max-per-repo", type=int, default=None, help="at most M tasks per repo (fewest calls first)")
    s.add_argument("--tasks-file", default=None, help="restrict to these row or task ids (one per line)")
    s.add_argument("--max-bad-calls", type=int, default=0, help="drop tries with more malformed+rejected calls")
    s.add_argument("--max-repeated", type=int, default=2, help="drop tries with more repeated calls")
    s.add_argument("--drop-tool-responses-role", action="store_true",
                   help="drop tries served with role tool_responses (model path with 'gemma4', formab_*): kept by "
                        "default, rendered as role tool like the eval agent")
    s.add_argument("--agent", default=SelfSelection.agent, help="eval agent whose system prompt + tools render")
    s.add_argument("--loss-on", default="all", choices=["all", "action"])
    sft_build.add_val_args(s)
    m = sub.add_parser("mix", help="concatenate packed sets with per-source task caps")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--inputs", nargs="+", required=True, help="DIR[:CAP] built sets, earlier inputs win overlaps")
    m.add_argument("--seed", type=int, default=0, help="seed of the per-input task draw under a cap")


def run(a):
    if a.cmd == "mix":
        return mix(a.inputs, a.out, a.seed)
    if a.hints and not a.ledger:
        sys.exit("--hints needs --ledger (the hinted tries' own ledger)")
    sources = a.sources or (["hint"] if a.hints else list(DEFAULT_SOURCES))
    if ("adapter" in sources) != bool(a.adapters):
        sys.exit("--sources adapter and --adapters go together (name the adapter policies that count)")
    sel = SelfSelection(sources=sources, per_task=a.per_task, max_calls=a.max_calls, max_kaggle_s=a.max_kaggle_s,
                        difficulty=a.difficulty, max_per_repo=a.max_per_repo, tasks=sft_build.read_tasks(a.tasks_file),
                        max_bad_calls=a.max_bad_calls, max_repeated=a.max_repeated,
                        drop_tool_responses_role=a.drop_tool_responses_role, agent=a.agent, ledger=a.ledger,
                        hints=a.hints, mixed_only=a.mixed_only, weight=a.weight, dedupe=a.dedupe,
                        extra_ledgers=a.extra_ledgers, adapters=a.adapters)
    return build(sel, a.out, a.loss_on, a.val_tasks, a.val_seed)
