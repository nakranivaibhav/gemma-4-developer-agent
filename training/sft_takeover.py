"""Pack takeover runs into SFT sequences: loss only on DeepSeek's turns (2026-11-07).

Input: takeover.py export files (runs/sft/takeover_<variant>/grape_in.jsonl): one row per DeepSeek call of a SOLVED
try, {"rollout_id", "step", "context", "target_full", "target_thought", ...}, rendered in E2B's chat template. The
E2B prefix (replayed calls) and the tool results are context only.

Rows of one try are joined while each context extends the text so far (training/sft_data.py pack); a history
compaction starts a new sequence. Spans are token ranges [n_ctx, n_total) of each DeepSeek call.

usage: uv run training/sft_takeover.py OUT_DIR IN.jsonl [IN.jsonl ...] [--max-tokens 32768] [--drop-empty-thought]
       [--val-tasks N --val-seed S] [--drop-thought-regex RE] [--max-teacher-calls N] [--drop-hunt-tries]
       [--grape-scores SCORES.jsonl --grape-mask-frac F] [--label-cap N] [--loss-authors A [A ...]]
  --loss-authors (2026-11-09, hand-back / mixing runs exported with takeover.py export --authors teacher e2b_live
  e2b_replay): only rows of these authors get loss; the others stay in the sequence as context (default: every row,
  as before). --max-teacher-calls counts the teacher's rows only (author "teacher" or no author field).
  --label-cap (2026-11-09, DAgger labels from kits/swe-agent/teacher/relabel.py, author teacher_label): keep at most N
  label rows per try, those whose tool differs from the executed one first, then by step. A label is a branch, so it
  packs as its own sequence (its context does not extend the executed trajectory).
  GRAPE mask (2026-11-09; arXiv 2502.04194, "the best SFT data are those that fit" the student): with one teacher
  answer per state there is nothing to pick between, so the adaptation is to MASK the loss on the F fraction of
  teacher calls base E2B finds least likely (training/grape_score.py target_full_lp, lowest first); they stay as
  context, so the trajectory is unchanged.
  OUT_DIR/packed.jsonl (sft_train.py input) + val.jsonl (N whole tasks held out, 2026-11-08) + build_summary.json
  (task_ids / val_task_ids, so training/sft_self.py mix can combine it with other sets)
  --keep-ids / --drop-ids (2026-11-16, docs/splits.md): only tries of one train set (train_v4 / train_small_v4), minus
  test_v5/sft_drop.ids and the Kaggle reserve; any test_v5 task left in the input stops the build.
  Held-out filter (2026-11-18, always on): a task on sft_drop.ids, in the Kaggle reserve or from a repo with an
  outside test task (data/outside/test_v5/train_drop_repos.txt) is dropped and counted in the log, also when the caller
  passes no --drop-ids. Before this only exact test ids were checked and the repo rule depended on the caller's list.
  --mask-failed / --mask-repeats (2026-11-16, the SFT data audit's "cleaner loss" proposal): a call whose tool result
  says status error, or that repeats an earlier call of the same try word for word with no successful edit_file /
  write_file in between (2026-11-17 narrow fix: reruns, re-reads and resubmits after an edit keep their loss), stays
  as context with no loss.
  --mask-call-regex RE (2026-11-18, prompt audit): a call whose text after the thought matches RE stays as context
  with no loss. First use: 'head - [0-9]+', the search example's "| head -20" written with a space, which fails with
  "cannot open '20'" (in 251 of the 2,323 tries of sft_v7_clean; 43 such calls kept their loss after --mask-failed).
  --cut-at-budget-refusal (2026-11-17, tool-call budget check): a try whose tool result says BudgetExceeded (the
  harness refused a call past the tool budget; tries collected with KAGGLE_CALL_STOP=1 end there and have none) loses
  the refused call and every row after it; the rows before it stay.
"""
import argparse
import collections
import hashlib
import csv
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "data/external/models/gemma-4-e2b-it-qat-w4a16-ct"


def held_out(tasks, root=ROOT) -> set:
    """The tasks that may not reach SFT training under the test_v5 split (docs/splits.md), whatever variant suffix
    (_pr, _interface) they carry: on sft_drop.ids, in the Kaggle reserve, or from a repo that has an outside test task
    (train_drop_repos.txt). The exact-id checks in main() do not see another task of a held-out repo."""
    d = Path(root) / "data/outside/test_v5"
    ids = lambda f: {l.strip() for l in open(d / f) if l.strip()} if (d / f).exists() else set()
    stem = lambda t: re.sub(r"(?<=\d)_[a-z]+$", "", t)
    listed = {stem(t) for t in ids("sft_drop.ids") | ids("kaggle_to_train.ids")}
    repos = {r.lower() for r in ids("train_drop_repos.txt")}

    def repo(t):
        m = re.match(r"(.+?)__(.+)-\d+$", stem(t))
        return f"{m[1]}/{m[2]}".lower() if m else None
    return {t for t in tasks if stem(t) in listed or repo(t) in repos}


def cut_at_budget_refusal(rows):
    """(rows without each try's first refused call and what follows it, number of tries cut)."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["rollout_id"]].append(r)
    drop, cut = set(), 0
    for rs in by.values():
        rs.sort(key=lambda r: r["step"])
        for i in range(len(rs) - 1):                                  # the tool result opens the next row's new text
            head = rs[i]["context"] + rs[i]["target_full"]
            nxt = rs[i + 1]["context"]
            if nxt.startswith(head) and "BudgetExceeded" in nxt[len(head):]:
                drop |= {r["state_id"] for r in rs[i:]}
                cut += 1
                break
    return [r for r in rows if r["state_id"] not in drop], cut


def teacher_share(packed, share, seed, stats):
    """--teacher-share: drop the loss span of student calls until the teacher wrote `share` of the trained calls.
    Order: calls of takeover tries (author not "self") before the student's own solved tries, each group in a seeded
    order (sha256 of seed, run id, span start), so a rebuild drops the same calls."""
    assert 0.0 < share < 1.0, share
    spans = [(s, j) for s in packed for j in range(len(s["spans"]))]
    n_teacher = sum(s["_authors"][j] == "teacher" for s, j in spans)
    student = [(s, j) for s, j in spans if s["_authors"][j] != "teacher"]
    drop_n = max(0, len(student) - int(n_teacher * (1.0 - share) / share))
    key = lambda x: (x[0]["_authors"][x[1]] == "self",
                     hashlib.sha256(f'{seed}|{x[0]["run_id"]}|{x[0]["spans"][x[1]][0]}'.encode()).hexdigest())
    gone = collections.defaultdict(set)
    for s, j in sorted(student, key=key)[:drop_n]:
        gone[id(s)].add(j)
        stats["masked_teacher_share"] += 1
        stats["trained_calls"] -= 1
        stats["trained_" + s["_authors"][j]] -= 1
    for s in packed:
        if id(s) in gone:
            keep = [j for j in range(len(s["spans"])) if j not in gone[id(s)]]
            for k in ("spans", "_targets", "_authors"):
                s[k] = [s[k][j] for j in keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--max-tokens", type=int, default=32_768)
    ap.add_argument("--drop-empty-thought", action="store_true", help="no loss on calls with an empty thought")
    ap.add_argument("--val-tasks", type=int, default=0, help="hold out N whole tasks (base task ids) as val.jsonl")
    ap.add_argument("--val-seed", type=int, default=0)
    ap.add_argument("--max-teacher-calls", type=int, default=None,
                    help="drop whole tries with more teacher calls (tko2: long Flash runs are command-heavy)")
    ap.add_argument("--drop-hunt-tries", action="store_true", help="drop whole tries with any hunt call")
    ap.add_argument("--drop-thought-regex", default=None,
                    help="no loss on calls whose thought matches (case-insensitive), e.g. teacher-only note leaks")
    ap.add_argument("--grape-scores", type=Path, default=None, help="training/grape_score.py output (state_id + target_full_lp)")
    ap.add_argument("--grape-mask-frac", type=float, default=0.0, help="mask the loss on this lowest-lp fraction of calls")
    ap.add_argument("--label-cap", type=int, default=None, help="at most N teacher_label rows per try (disagreeing first)")
    ap.add_argument("--loss-authors", nargs="+", default=None, help="loss only on rows of these authors (default: all)")
    ap.add_argument("--unsolved-loss-authors", nargs="*", default=None,
                    help="in tries exported as unsolved (row solved=false, takeover.py export --all-tries): loss only on "
                         "rows of these authors (default: same rule as solved tries; no author = context only)")
    ap.add_argument("--keep-ids", type=Path, default=None, help="keep only tries of the tasks in this id list (a train set)")
    ap.add_argument("--drop-ids", type=Path, nargs="+", default=[], help="drop tries of the tasks in these id lists")
    ap.add_argument("--mask-failed", action="store_true", help="no loss on a call whose tool result has status error")
    ap.add_argument("--mask-call-regex", default=None,
                    help="no loss on a call whose text after the thought matches, e.g. 'head - [0-9]+' (a broken pipe the "
                         "model copies from the prompt's search example; it often ends with status success)")
    ap.add_argument("--mask-repeats", action="store_true", help="no loss on a call identical to an earlier one of the try with no successful edit in between")
    ap.add_argument("--teacher-share", type=float, default=None,
                    help="e.g. 0.6: when the teacher wrote less than this share of the trained calls, take the loss off "
                         "student calls (takeover tries first, the student's own solved tries last; seeded by "
                         "--share-seed) until it does. Counted in calls, not tokens")
    ap.add_argument("--share-seed", type=int, default=0)
    ap.add_argument("--cut-at-budget-refusal", action="store_true", help="drop a try's rows from its first refused (BudgetExceeded) call on")
    a = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    test_ids = {r["id"] for r in csv.DictReader(open(ROOT / "tasks/test_v4.csv"))}
    rows = []
    for p in a.inputs:
        rows += [json.loads(l) for l in open(p)]
    leak = {r["task"] for r in rows} & {t.removesuffix("_pr") for t in test_ids} | ({r["task"] for r in rows} & test_ids)
    assert not leak, f"test_v4 tasks in the input: {sorted(leak)[:5]}"
    ids = lambda p: {l.strip() for l in open(p) if l.strip()}
    if a.keep_ids or a.drop_ids:                                       # train set / drop lists (docs/splits.md)
        keep = ids(a.keep_ids) if a.keep_ids else None
        drop = set().union(*(ids(p) for p in a.drop_ids)) if a.drop_ids else set()
        n0 = len(rows)
        rows = [r for r in rows if (keep is None or r["task"] in keep) and r["task"] not in drop]
        print(f"id filter: kept {len(rows)} of {n0} rows")
    v5 = ROOT / "data/outside/test_v5"
    if v5.exists():                                                   # no test_v5 task may reach training
        t5 = ids(v5 / "test_v5_outside.ids") | ids(v5 / "test_v5_kaggle.ids")
        leak5 = {r["task"] for r in rows} & (t5 | {t + "_pr" for t in t5} | {t.removesuffix("_pr") for t in t5})
        assert not leak5, f"test_v5 tasks in the input: {sorted(leak5)[:5]}"
    out_tasks = held_out({r["task"] for r in rows})                   # always, with or without --drop-ids
    if out_tasks:
        n0 = len(rows)
        rows = [r for r in rows if r["task"] not in out_tasks]
        print(f"held-out filter: dropped {n0 - len(rows)} rows of {len(out_tasks)} tasks (test repos, sft_drop.ids, "
              f"Kaggle reserve), e.g. {sorted(out_tasks)[:3]}")

    if a.cut_at_budget_refusal:
        n0, rows, cut = len(rows), *cut_at_budget_refusal(rows)
        print(f"budget refusal: {cut} tries cut, kept {len(rows)} of {n0} rows")

    failed, repeats = set(), set()                                    # --mask-failed / --mask-repeats
    if a.mask_failed or a.mask_repeats:
        call_re = re.compile(r"<\|tool_call>.*?<tool_call\|>", re.S)
        rs_by = collections.defaultdict(list)
        for r in rows:
            rs_by[r["rollout_id"]].append(r)
        for rs in rs_by.values():
            rs.sort(key=lambda r: r["step"])
            seen = set()                                              # calls since the last successful edit
            for i, r in enumerate(rs):
                call = "".join(call_re.findall(r["target_full"]))
                if call and call in seen:
                    repeats.add(r["state_id"])
                seen.add(call)
                ok = True
                if i + 1 < len(rs):                                   # the tool result opens the next row's new text
                    head = r["context"] + r["target_full"]
                    nxt = rs[i + 1]["context"]
                    if nxt.startswith(head):
                        res = nxt[len(head):].split("<tool_response|>", 1)[0][:600]
                        if re.search(r'"status":\s*"error"', res):
                            failed.add(r["state_id"])
                            ok = False
                if ok and re.search(r"call:(edit_file|write_file)\b", call):
                    seen = set()      # the code changed: a rerun of a test, a re-read or a resubmit after it is no repeat
        print(f"failed calls {len(failed)}, repeated calls {len(repeats)} (of {len(rows)} rows)")

    grape_masked = set()
    if a.grape_scores:
        lp = {}
        for line in open(a.grape_scores):
            g = json.loads(line)
            if g.get("target_full_lp") is not None:
                lp[g["state_id"]] = g["target_full_lp"]
    if a.label_cap is not None:
        labs = collections.defaultdict(list)
        for r in rows:
            if r.get("author") == "teacher_label":
                labs[r["rollout_id"]].append(r)
        drop = set()
        for rs in labs.values():
            rs.sort(key=lambda r: (r.get("label_tool") == r.get("executed_tool"), r["step"]))
            drop |= {r["state_id"] for r in rs[a.label_cap:]}
        rows = [r for r in rows if r["state_id"] not in drop]
        print(f"label cap {a.label_cap}: kept {sum(len(v) for v in labs.values()) - len(drop)} of "
              f"{sum(len(v) for v in labs.values())} labels")
    by = collections.defaultdict(list)
    for r in rows:
        by[r["rollout_id"]].append(r)
    stats = collections.Counter()
    for rid in list(by):
        n_teacher = sum(r.get("author", "teacher") == "teacher" for r in by[rid])
        if a.max_teacher_calls is not None and n_teacher > a.max_teacher_calls:
            stats["tries_dropped_long"] += 1
            del by[rid]
        elif a.drop_hunt_tries and any(r.get("hunt") for r in by[rid]):
            stats["tries_dropped_hunt"] += 1
            del by[rid]
    stats["tries_kept"] = len(by)
    if a.grape_scores:                                                # rank among the kept tries only
        kept = [r for rs in by.values() for r in rs]
        missing = sum(r["state_id"] not in lp for r in kept)
        assert missing <= 0.01 * len(kept), f"{missing} kept rows have no GRAPE score"
        ranked = sorted((lp[r["state_id"]], r["state_id"]) for r in kept if r["state_id"] in lp)
        grape_masked = {sid for _, sid in ranked[:int(a.grape_mask_frac * len(ranked))]}
        stats["grape_missing"] = missing
        if grape_masked:
            print(f"GRAPE: mask {len(grape_masked)}/{len(ranked)} calls, lp cut {ranked[len(grape_masked) - 1][0]:.3f}")
    packed = []
    for rid, rs in by.items():
        seq = None
        for r in sorted(rs, key=lambda r: r["step"]):
            ctx = tok(r["context"], add_special_tokens=False)["input_ids"]
            full = tok(r["context"] + r["target_full"], add_special_tokens=False)["input_ids"]
            assert full[:len(ctx)] == ctx, (rid, r["step"])           # clean token boundary
            if len(full) > a.max_tokens:
                stats["dropped_too_long"] += 1
                continue
            if seq is not None and r["context"].startswith(seq["text"]):
                seq["text"] = r["context"] + r["target_full"]
            else:
                if seq is not None:
                    stats["new_segment"] += 1
                seq = {"run_id": rid, "task": r["task"], "model": "deepseek-flash",
                       "variant": r.get("variant"), "format": r.get("format"), "text": r["context"] + r["target_full"],
                       "spans": [], "_targets": [], "_authors": []}
                packed.append(seq)
            seq["n_tokens"] = len(full)
            if a.drop_empty_thought and not r.get("target_thought"):
                stats["masked_empty_thought"] += 1
                continue
            if a.drop_thought_regex and re.search(a.drop_thought_regex, r.get("target_thought") or "", re.I):
                stats["masked_thought_regex"] += 1
                continue
            if a.mask_failed and r["state_id"] in failed:
                stats["masked_failed"] += 1
                continue
            if a.mask_call_regex:
                th = r.get("target_thought") or ""
                call = r["target_full"][len(th):] if th and r["target_full"].startswith(th) else r["target_full"]
                if re.search(a.mask_call_regex, call):
                    stats["masked_call_regex"] += 1
                    continue
            if a.mask_repeats and r["state_id"] in repeats:
                stats["masked_repeat"] += 1
                continue
            if r["state_id"] in grape_masked:
                stats["masked_grape"] += 1
                continue
            if (a.unsolved_loss_authors is not None and r.get("solved") is False
                    and r.get("author", "teacher") not in a.unsolved_loss_authors):
                stats["context_only_unsolved_" + str(r.get("author"))] += 1
                continue
            if a.loss_authors is not None and r.get("author", "teacher") not in a.loss_authors:
                stats["context_only_" + str(r.get("author"))] += 1
                continue
            seq["spans"].append([len(ctx), len(full)])
            seq["_targets"].append(r["target_full"])
            seq["_authors"].append(str(r.get("author", "teacher")))
            stats["trained_calls"] += 1
            stats["trained_" + str(r.get("author", "teacher"))] += 1
            stats["trained_in_unsolved"] += r.get("solved") is False
    if a.teacher_share is not None:
        teacher_share(packed, a.teacher_share, a.share_seed, stats)
    for s in packed:
        s.pop("_authors")
    packed = [s for s in packed if s["spans"]]
    n_loss = 0
    for s in packed:                                                   # spans decode back to the targets
        ids = tok(s["text"], add_special_tokens=False)["input_ids"]
        assert len(ids) == s["n_tokens"]
        for (x, y), t in zip(s["spans"], s.pop("_targets")):
            # the tokenizer reads a literal U+2581 (SentencePiece's space mark, seen in a teacher thought) as a space
            assert tok.decode(ids[x:y], skip_special_tokens=False).replace("\u2581", " ") == t.replace("\u2581", " "), \
                (s["run_id"], x, y)
            n_loss += y - x
    a.out.mkdir(parents=True, exist_ok=True)
    base = lambda t: t.removesuffix("_pr")                                # sft_build.base_task
    tasks = sorted({base(s["task"]) for s in packed})
    val = set(random.Random(a.val_seed).sample(tasks, a.val_tasks)) if a.val_tasks else set()
    train = [s for s in packed if base(s["task"]) not in val]
    with open(a.out / "packed.jsonl", "w") as f:
        for s in train:
            f.write(json.dumps(s) + "\n")
    if val:
        with open(a.out / "val.jsonl", "w") as f:
            for s in packed:
                if base(s["task"]) in val:
                    f.write(json.dumps(s) + "\n")
    summ = {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "inputs": [str(p) for p in a.inputs],
            "tries": len(by), "tasks": len({r["task"] for rs in by.values() for r in rs}), "input_rows": len(rows), "sequences": len(train),
            "tokens": sum(s["n_tokens"] for s in train), "loss_tokens": sum(y - x for s in train for x, y in s["spans"]),
            "task_ids": sorted({s["task"] for s in train}), "val_task_ids": sorted(val),
            "val": {"sequences": len(packed) - len(train)} if val else None,
            "longest": max(s["n_tokens"] for s in packed), "stats": dict(stats),
            "by_variant": dict(collections.Counter(f'{s["format"]}/{s["variant"]}' for s in packed))}
    json.dump(summ, open(a.out / "build_summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
