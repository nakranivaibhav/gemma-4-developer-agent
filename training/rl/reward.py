"""Ledger row -> reward, or excluded.

Reward is 1 only when the verifier resolves the task inside the Kaggle clock (`resolved_kaggle`, set by
kits/swe-agent/run/kaggle_clock.py: resolved and not cut). A fail, a cut, an empty patch, or an ending the policy
caused (no submit, tool-call / turn budget, context overflow) is 0.

Outcome "at_cut" (2026-11-13, classify's `outcome`; "strict" above stays the default): a cut try is scored as Kaggle
scores a task its time cap stops. Kaggle's harness (swegemma agent_runner) takes the submitted patch, else the edits on
disk, and tests them; only a timed-out task with no patch at all is 0 untested. Our clock stops a try through that same
path, so the row's `resolved` is that verdict: a cut try whose patch passes is reward 1 (kind "cut_solved"), any other
cut stays 0 (kind "cut"). Tries that were not cut score the same in both.
Known difference: a cut row is scored before the infra patterns are read, so under at_cut a cut try whose patch could
not be tested for a machine reason is 0, not excluded (0 of 6,321 cut rows on file carry such a text, 2026-11-13).
What at_cut takes away: under strict every cut is 0, which pushes the policy to finish inside the clock; under at_cut a
try with a passing edit on disk loses nothing by running to the cap. Watch the cut rate and the mean kaggle_s per step
when it is on: Kaggle's 12 h limit is over all tasks, and a submission that overruns it scores nothing.

A try that ended on an infrastructure problem (server error, request timeout, Docker error, a crash in the runner,
the 240-min hang guard) is EXCLUDED: scoring it 0 would punish the policy for a broken machine. A Kaggle-clock cut
(row kaggle_cut) is reward 0 whatever its error text says: the clock stops the agent through the same session-timeout
path a hang takes, so its text looks like a hang (see classify). An error text not
in either list is also excluded, and counted, so a new failure kind is seen instead of silently scored.

Nudge penalty (rollout.nudge_penalty, applied in rollouts.build): a text-only answer makes the harness send a
"continuation_nudge" and the try goes on. e2b_v2 (2026-10-31) learned to lean on it: by step 29, 29 of 54 solved
tries had been nudged, so the text answer that drew the nudge was rewarded with the solve. The training reward is the
outcome reward minus nudge_penalty per nudge in the try's trace; a no-submit ending (3 nudges) gets -3 x the penalty.
The outcome itself (solved or not, pool growth, eval rates) is unchanged.

Turn mode (rollout.nudge_mode = "turn", 2026-11-02, e2b_v4): the per-try penalty above is spread over every token of
the try, and failed tries make more model calls than solved ones (e2b_v4: 7-10 vs 5-7), so the try-level signal also
pushed the act of calling a tool down; e2b_v4's nudged tries rose from 1% to 44% of the batch by step 15 although
nudged tries got a negative advantage at every step. In turn mode the try's reward is the outcome alone and only the
reply that drew the nudge is penalised: the answer text (after the model's last thought) of every model call that
made no tool call (none the server's parser reads: TOOL_CALL) before the try's first submit_patch call gets advantage -nudge_penalty (batch.make). A plain-text
reply AFTER submit_patch ("I have submitted the patch") is the normal ending and is left alone. On e2b_v4 steps
5/10/15 this rule matches the trace's nudge count on 98% of 1,480 tries (the rest: a 4th text reply that ended the
try after 3 nudges, or a nudge after a rejected tool call).

Failed edits (2026-11-18, `edits` below; verl runs: ext.reward.mask_failed_edits, applied in verl_ext/rows.py): a
reply whose edit_file call the tool refused (FileEditError, nothing written) can be left out of the loss, in solved
and failed tries alike, so the try's advantage no longer lands on the act of calling edit_file. An edit the tool
applied keeps the try's advantage.

Blind retries (2026-11-19, `blind_retries` below; verl runs: ext.reward.failed_edit_retry_penalty, applied in
verl_ext/rows.py): e4b_small2 masked every refused edit and its refused edits per try went from 1.3 to 14.6 in 15
steps; at step 1, 68% of refused edits came right after another refused edit, 36% as the same call again. A reply that
edits a file again right after the tool refused its edit of that file, with no other tool call in between, gets
advantage min(the try's, -penalty) on all its tokens, in solved and failed tries alike (turn mode's floor). The
first refused edit is not penalised; the mask rule above decides whether it trains.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

NUDGE_EVENT = "continuation_nudge"     # swegemma agent_runner's event_type for the harness's "please continue" step

# endings the policy caused: reward 0, the try is kept
POLICY_ERRORS = {
    "no_submit": r"^Agent completed execution without calling submit_patch",
    "tool_budget": r"^Agent exceeded tool call budget",
    "turn_budget": r"^Agent exceeded turns budget",
    "context_overflow": r"ContextWindowExceededError",
    "pytest_exit": r"^Missing JUnit XML report",   # the agent's patch makes the test run exit early
    # outside (SWE-rebench) tasks: the verifier's own fail verdict (kits/swe-agent/outside/outside.py), a plain fail
    "tests_failed": r"^\d+ required test\(s\) not passed",
    "test_timeout": r"^test command timed out after",
    # the Kaggle verifier's own anti-cheat / fail verdicts (2026-11-04 QA: they fell through to unknown_error and were
    # EXCLUDED, so a reward hack the harness caught carried no penalty)
    "verifier_reject": r"^(Required test node did not pass|No passing tests recorded in JUnit XML|Test failures/errors "
                       r"recorded in JUnit XML|Pytest stdout summary indicates zero or no passing tests|Malformed JUnit "
                       r"XML report|No <testsuite> elements found in JUnit XML)",
    # the agent's own patch does not apply (Kaggle lane / outside lane wording); a broken TEST patch stays unknown
    "patch_apply": r"^(Failed to apply agent patch|agent patch did not apply)",
}
# endings caused by the machine: the try is excluded
INFRA_ERRORS = {
    "server_error": r"InternalServerError|ServiceUnavailable|APIConnectionError|Connection refused",
    "request_timeout": r"litellm\.Timeout|APITimeoutError|Request timed out",
    "bad_request": r"^(?!.*ContextWindowExceededError).*BadRequestError",   # context overflow is the policy's
    "docker": r"UnixHTTPConnectionPool|docker\.errors|Evaluation error",
    "hang_guard": r"^Agent exceeded session timeout",
}


@dataclass(frozen=True)
class Outcome:
    reward: float | None              # None = excluded
    kind: str                         # solved | unsolved | cut | cut_solved (outcome at_cut) | policy:<x> | infra:<x> | runner_crash | unknown_error

    @property
    def excluded(self) -> bool:
        return self.reward is None


OUTCOMES = ("strict", "at_cut")


def resolved_at_cut(row: dict) -> bool:
    """Kaggle's verdict for the try: solved, with a cut try judged on the patch it had at the cut. Rows from before
    2026-11-13 have no `resolved_at_cut`; it is derived as kaggle_clock.row() writes it. A cut that did not stop the
    try (kaggle_cut_stopped False or None: only the tool-call cap was set, rows from before the cut hook) gets no
    credit: the try went on making model calls past Kaggle's cap. That is the careful reading, not a proven fail (the
    clock refuses every edit after the cut); the ledgers of 2026-11-13 hold no such row with the hook on."""
    v = row.get("resolved_at_cut")
    if v is None:
        v = bool(row.get("resolved")) and (not row.get("kaggle_cut") or row.get("kaggle_cut_stopped") is True)
    if v and not row.get("resolved"):
        raise ValueError(f"{row.get('run_id')}/{row.get('id')}: resolved_at_cut true, resolved not")
    return bool(v)


def classify(row: dict, outcome: str = "strict") -> Outcome:
    if outcome not in OUTCOMES:
        raise ValueError(f"outcome {outcome!r}: one of {OUTCOMES}")
    if "error" in row and "resolved" not in row:        # run_tasks.py caught an exception: no result at all
        return Outcome(None, "runner_crash")
    # A tool call that failed on the Docker connection (trace_stats.infra_tool_errors; run_tasks.py already retried
    # what was safe to retry): the try saw a broken sandbox, so its outcome says nothing about the policy. Checked before
    # the clock cut, because the error itself costs calls and time. 2026-11-15 (e4b_m2): in a link outage 74% of step
    # 25's tries had one, they were scored 0 and trained on (6.5% solved vs 15% for clean tries).
    if (row.get("trace_stats") or {}).get("infra_tool_errors"):
        return Outcome(None, "infra:tool_connection")
    err = row.get("harness_error")
    rk = row.get("resolved_kaggle")
    # A Kaggle-clock cut is checked BEFORE the infra patterns (fixed 2026-11-04). The clock stops the agent by expiring
    # the harness's own asyncio session timeout, so a cut row carries harness_error "Agent exceeded session timeout
    # (45.0 min)" although it ran ~10 min: matched as infra:hang_guard first, the cut was EXCLUDED, and a try too long
    # for Kaggle got no gradient at all (rl_e2b_v6: 57-74 cut tries per step dropped by steps 26-28, while output
    # length grew). The clock only fires on the policy's own token + tool-call count, so a cut is always reward 0.
    if row.get("kaggle_cut"):
        if rk:
            raise ValueError(f"{row.get('run_id')}/{row.get('id')}: kaggle_cut and resolved_kaggle both true")
        if outcome == "at_cut" and resolved_at_cut(row):
            return Outcome(1.0, "cut_solved")
        return Outcome(0.0, "cut")
    # The tool-call budget ended the try (kaggle_clock KAGGLE_CALL_STOP, 2026-11-17). Like a cut, it stops the agent
    # through the session timeout, so the row carries the hang-guard text: read it here, before the infra patterns.
    # The harness tested the patch the try had (submitted, else the edits on disk), so resolved_kaggle is the verdict.
    # outside rows keep the agent's own ending in outside.agent_error (2026-11-04): with a patch on disk the verifier's
    # verdict takes harness_error, so a server failure mid-try is only visible there
    infra = [name for text in (err, (row.get("outside") or {}).get("agent_error")) if text
             for name, pat in INFRA_ERRORS.items() if re.search(pat, text)]
    if row.get("kaggle_call_stop"):
        # a server or Docker failure in the same try still leaves it out; the hang-guard text is the stop itself
        other = [name for name in infra if name != "hang_guard"]
        if other:
            return Outcome(None, f"infra:{other[0]}")
        if rk is None:
            raise ValueError(f"{row.get('run_id')}/{row.get('id')}: kaggle_call_stop without resolved_kaggle")
        return Outcome(1.0 if rk else 0.0, "policy:tool_budget")
    if infra:
        return Outcome(None, f"infra:{infra[0]}")
    if rk is None:
        raise ValueError(f"{row.get('run_id')}/{row.get('id')}: no resolved_kaggle; RL rollouts need the Kaggle clock on")
    if err:
        for name, pat in POLICY_ERRORS.items():
            if re.search(pat, err):
                return Outcome(1.0 if rk else 0.0, f"policy:{name}")
        return Outcome(None, "unknown_error")
    return Outcome(1.0, "solved") if rk else Outcome(0.0, "unsolved")


def nudges(row: dict, root: Path) -> int:
    """Number of continuation nudges in this try's trace (root / row["trace"])."""
    if not row.get("trace"):
        raise ValueError(f"{row.get('run_id')}/{row.get('id')}: no trace; the nudge penalty needs one")
    steps = json.loads((root / row["trace"]).read_text()).get("steps", [])
    return sum(1 for s in steps if (s.get("extra") or {}).get("event_type") == NUDGE_EVENT)


# vLLM's gemma4_tool_parser: a reply holds a tool call only where this matches; anything else reaches the harness as
# text, and the harness nudges a reply with no tool call.
TOOL_CALL = re.compile(r"<\|tool_call>call:([\w\-\.]+)\{(.*?)\}<tool_call\|>", re.DOTALL)


def _answer_text(ids: list[int], decode, channel_end_id: int | None = None) -> str:
    """Decoded answer portion of a completion (after the last <channel|> thought close), so a <|tool_call>...
    snippet mentioned inside thinking text is never mistaken for an executed tool call."""
    if channel_end_id is not None:
        return decode(ids[answer_start(ids, channel_end_id):])
    text = decode(ids)
    return text.rsplit("<channel|>", 1)[-1] if "<channel|>" in text else text


def nudge_turns(calls: list[dict], tool_call_id: int, decode,
                channel_end_id: int | None = None) -> list[int]:
    """Indices (into `calls`) of the model calls with no tool call the server could parse before the try's first
    submit_patch call: the replies the harness nudges (turn mode, see the module doc). decode(ids) -> str, special
    tokens kept.
    2026-11-15 (e4b_m2): this took any reply holding the <|tool_call> token as a tool call. Broken calls such as
    `<|tool_call>call:git diff --short && git diff<|"|>}<tool_call|>` (no run_command{command:) hold it, get no tool
    call from the parser and draw a nudge, so they went unpenalised; nudges per try rose from ~0.05 (steps 1-18) to
    3.0 (step 27), 76% of step 27's nudged replies being that `call:git diff` form."""
    out, submitted = [], False
    for i, c in enumerate(calls):
        ids = c["completion_ids"]
        names = ([m.group(1) for m in TOOL_CALL.finditer(_answer_text(ids, decode, channel_end_id))]
                 if tool_call_id in ids else [])
        if not names:
            if not submitted:
                out.append(i)
        elif "submit_patch" in names:
            submitted = True
    return out


# One tool reply as the Gemma 4 template shows it in the next call's prompt, with the start of its JSON value:
# <|tool_response>response:edit_file{value:<|"|>{"status": "error", "error_type": "FileEditError", ...}<|"|>}<tool_response|>
TOOL_REPLY = re.compile(r'<\|tool_response>response:([\w\-\.]+)\{value:<\|"\|>'
                        r'(?:\{"status": "(\w+)"(?:, "error_type": "(\w+)")?)?')
EDIT_TOOL, EDIT_ERROR = "edit_file", "FileEditError"


def tool_replies(calls: list[dict], k: int, tool_response_id: int, decode,
                 channel_end_id: int | None = None) -> list[tuple] | None:
    """(tool, status, error type) of the tool replies to model call k, one per tool call of its reply, read from call
    k + 1's prompt: its last <|tool_response> blocks, as many as the reply has tool calls. The harness calls the model
    again right after the tools answered, so the last replies a prompt shows answer the call before it. Where the
    next prompt continues call k's, only what it adds is read. Where it does not (a compaction summary replaced the
    history; the harness still shows the last tool calls and their replies at the end), the whole prompt is.
    None when they cannot be read: call k is the try's last, or the blocks found are not one per tool call with the
    tools' names in order."""
    if k + 1 >= len(calls):
        return None
    names = [m.group(1) for m in TOOL_CALL.finditer(_answer_text(calls[k]["completion_ids"], decode, channel_end_id))]
    prompt, nxt = calls[k]["prompt_ids"], calls[k + 1]["prompt_ids"]
    start = len(prompt) if nxt[:len(prompt)] == prompt else 0
    at = [i for i in range(start, len(nxt)) if nxt[i] == tool_response_id][-len(names):] if names else []
    if not names or len(at) != len(names):
        return None
    got = [m.groups() for m in TOOL_REPLY.finditer(decode(nxt[at[0]:]))]
    return got if [g[0] for g in got] == names else None


@dataclass(frozen=True)
class Edits:
    """The edit_file calls of one try, by model call (0-based indices into its calls)."""
    calls: tuple = ()        # model calls whose reply holds an edit_file call
    failed: tuple = ()       # ... and the tool answered that edit with a FileEditError: nothing was written
    applied: tuple = ()      # ... and the tool applied it (status ok)
    unread: tuple = ()       # ... and the tool reply could not be read (tool_replies gave None)


def edits(calls: list[dict], tool_call_id: int, tool_response_id: int, decode,
          channel_end_id: int | None = None) -> Edits:
    """Which model calls tried an edit, and how the tool answered. A failed edit is an edit_file call the tool
    refused with error_type FileEditError (old_string not found, found more than once, empty, equal to new_string,
    file not there): the file is unchanged. Not counted as failed: a call the tool-call budget refused
    (BudgetExceeded), a call with a missing argument (the reply has no status), and a reply that cannot be read.
    2026-11-17 (e4b_small1): 38% of edit attempts at step 1 failed this way; trained with the try's advantage they
    pushed edit_file down (the policy edited later each step and the run collapsed), see docs/fast_step.md."""
    tried, failed, applied, unread = [], [], [], []
    for k, c in enumerate(calls):
        ids = c["completion_ids"]
        if (tool_call_id not in ids or
                EDIT_TOOL not in [m.group(1) for m in TOOL_CALL.finditer(_answer_text(ids, decode, channel_end_id))]):
            continue
        tried.append(k)
        got = tool_replies(calls, k, tool_response_id, decode, channel_end_id)
        if got is None:
            unread.append(k)
            continue
        mine = [(status, kind) for name, status, kind in got if name == EDIT_TOOL]
        if any(status == "error" and kind == EDIT_ERROR for status, kind in mine):
            failed.append(k)
        elif any(status == "ok" for status, _ in mine):
            applied.append(k)
    return Edits(tuple(tried), tuple(failed), tuple(applied), tuple(unread))


# the file an edit_file call names: between Gemma's string marks, or plain quotes (the tool then gets the name with
# its quotes and refuses the edit: e4b_small2 step 15, check-jsonschema-466_pr; to this rule it is the same file)
EDIT_PATH = re.compile(r'filepath:(?:<\|"\|>(.*?)<\|"\|>|"(.*?)")', re.DOTALL)


def edit_path(args: str) -> str | None:
    """The file of an edit_file call, from the text between its braces; None when it names none. `./a.py`, `a.py`
    and `/testbed/a.py` are one file (the sandbox's work folder is /testbed)."""
    m = EDIT_PATH.search(args)
    path = (m.group(1) or m.group(2) or "").strip() if m else ""
    for head in ("/testbed/", "./"):
        while path.startswith(head):
            path = path[len(head):]
    return path or None


def blind_retries(calls: list[dict], tool_call_id: int, tool_response_id: int, decode,
                  channel_end_id: int | None = None) -> tuple:
    """Indices (into `calls`) of the blind retries: model calls whose edit_file call the tool refused
    (FileEditError), where the reply before it that made a tool call had been refused an edit of the same file and
    held edit_file calls only. So the model was told its text of the file is wrong and edited that file again
    without a read_file, a run_command or any other tool in between. Decided per reply, on what the model had seen:
    - the first refused edit of a file is not one, nor is a refused edit after a read, a command, a submit or an
      applied edit; a reply with no tool call the parser reads (text, a broken call) is skipped: nothing ran;
    - two edits in ONE reply were written before either answer came back, so the second is no retry of the first;
    - a read and a refused edit in one reply: the next call has seen the read, so it is not blind;
    - a reply whose tool answer cannot be read (reward.edits: unread) is neither a retry nor the start of one;
    - a refusal that is not a FileEditError (the call budget, a missing argument) is neither.
    Every blind retry is a failed edit of reward.edits."""
    out, before = [], set()          # before: files the last tool-calling reply was refused, if it only edited
    for k, c in enumerate(calls):
        ids = c["completion_ids"]
        found = ([(m.group(1), m.group(2)) for m in TOOL_CALL.finditer(_answer_text(ids, decode, channel_end_id))]
                 if tool_call_id in ids else [])
        if not found:
            continue
        refused = set()
        if any(name == EDIT_TOOL for name, _ in found):
            got = tool_replies(calls, k, tool_response_id, decode, channel_end_id)
            if got is not None:
                refused = {edit_path(args) for (name, args), (_, status, kind) in zip(found, got)
                           if name == EDIT_TOOL and status == "error" and kind == EDIT_ERROR} - {None}
        if refused & before:
            out.append(k)
        before = refused if all(name == EDIT_TOOL for name, _ in found) else set()
    return tuple(out)


WRITE_TOOLS, SUBMIT_TOOL = ("edit_file", "write_file"), "submit_patch"


def repeat_calls(calls: list[dict], tool_call_id: int, tool_response_id: int, decode,
                 channel_end_id: int | None = None) -> tuple[tuple, tuple]:
    """(first, more): indices (into `calls`) of the model calls that only repeat tool calls the model already made
    and can still see the answers to. `first` = every tool call of the reply ran once before, with the same name and
    the same arguments (text between the braces, stripped); `more` = each ran at least twice before. The count starts
    again where an earlier answer stops being true or stops being visible:
    - after a write that worked (edit_file or write_file answered ok): the files changed, so reading a file again or
      running the tests again is new work. A write whose answer cannot be read counts as one that worked;
    - where a call's prompt does not continue the call before it: the harness replaced the history with a summary,
      which drops the earlier tool answers (ADK's summarizer keeps text only), so reading again is the way back.
    A reply with one new tool call next to a repeated one is no repeat. submit_patch is never counted, and a reply
    with no other tool call the parser reads is skipped. A refused edit sent again unchanged is a repeat (nothing was
    written); where it is also a blind retry, rows.py takes the lower of the two floors.
    2026-11-21 (e4b_rubric1b): on test_v5 identical calls rose from 1.3 to 5.0 a try between steps 16 and 48, 80% of
    them with the first answer still in the prompt, and the tries stopped by the 50-call budget from 1% to 17%."""
    first, more, seen = [], [], Counter()
    for k, c in enumerate(calls):
        before = calls[k - 1]["prompt_ids"] if k else []
        if c["prompt_ids"][:len(before)] != before:
            seen.clear()
        ids = c["completion_ids"]
        found = ([(m.group(1), m.group(2).strip())
                  for m in TOOL_CALL.finditer(_answer_text(ids, decode, channel_end_id))]
                 if tool_call_id in ids else [])
        mine = [f for f in found if f[0] != SUBMIT_TOOL]
        if not mine:
            continue
        if all(seen[f] for f in mine):
            (first if min(seen[f] for f in mine) == 1 else more).append(k)
        wrote = False
        if any(name in WRITE_TOOLS for name, _ in mine):
            got = tool_replies(calls, k, tool_response_id, decode, channel_end_id)
            wrote = got is None or any(name in WRITE_TOOLS and status == "ok" for name, status, _ in got)
        if wrote:
            seen.clear()
        else:
            seen.update(mine)
    return tuple(first), tuple(more)


READ_TOOL = "read_file"
READ_START = re.compile(r"\bstart_line\s*:\s*(-?\d+)")
READ_END = re.compile(r"\bend_line\s*:\s*(-?\d+)")


def inverted_read_files(calls: list[dict], tool_call_id: int, decode,
                        channel_end_id: int | None = None) -> tuple[int, ...]:
    """Indices (into `calls`) of model calls whose answer holds a read_file call with an invalid line range
    (end_line < start_line, start_line <= 0, or end_line <= 0). Floors broken range jitter without penalising
    legitimate re-reads (docs/rl_diagnostics_2026-11-22.md: repeat_call_penalty=0.5 drove 153 inverted read_file
    calls in s0096 vs 3 in base)."""
    out = []
    for k, c in enumerate(calls):
        ids = c["completion_ids"]
        if tool_call_id not in ids:
            continue
        for m in TOOL_CALL.finditer(_answer_text(ids, decode, channel_end_id)):
            if m.group(1) != READ_TOOL:
                continue
            args = m.group(2)
            ms, me = READ_START.search(args), READ_END.search(args)
            s = int(ms.group(1)) if ms else None
            e = int(me.group(1)) if me else None
            if (s is not None and s <= 0) or (e is not None and e <= 0) or (s is not None and e is not None and e < s):
                out.append(k)
                break
    return tuple(out)


def answer_start(completion_ids: list[int], channel_end_id: int) -> int:
    """Index of the first answer token of a call: right after the model's last <channel|> (end of its thought), or 0
    when the call has no thought. Turn mode penalises completion_ids[answer_start:] of a nudged call."""
    last = -1
    for i, t in enumerate(completion_ids):
        if t == channel_end_id:
            last = i
    return last + 1
