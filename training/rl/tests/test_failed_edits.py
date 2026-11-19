"""Failed edits (reward.edits, reward.py doc): an edit_file call the tool refused with a FileEditError is found from
the captured calls alone, by the tool reply the next call's prompt shows. Synthetic ids; e4b_small1's real tries are
checked against their traces in docs/fast_step.md (2026-11-18).
Blind retries (reward.blind_retries): which of those refused edits came right after a refused edit of the same file
with no other tool in between; one test per case of the rule."""
from training.rl import reward
from training.rl.tests.conftest import CH, call

TC, TR = 900, 950                                   # <|tool_call>, <|tool_response>
EDIT, READ, SUBMIT, BROKEN = 901, 902, 903, 904     # the calls a reply can hold
FAIL, OK, BUDGET, NO_ARG, READ_OK, READ_QUOTE, FAIL_TWICE = 960, 961, 962, 963, 964, 965, 966
SUMMARY, FAKE = 77, 78
EDIT_B, EDIT_DOT, EDIT_ABS, EDIT_QUOTED, EDIT_NO_PATH, RUN, RUN_OK = 905, 906, 907, 908, 909, 910, 967

def reply(tool, value):
    return f'response:{tool}{{value:<|"|>{value}<|"|>}}<tool_response|>'

TEXT = {
    TC: "<|tool_call>", TR: "<|tool_response>",
    EDIT: 'call:edit_file{filepath:<|"|>a.py<|"|>,new_string:<|"|>x<|"|>,old_string:<|"|>y<|"|>}<tool_call|>',
    READ: 'call:read_file{filepath:<|"|>a.py<|"|>}<tool_call|>',
    SUBMIT: "call:submit_patch{}<tool_call|>",
    BROKEN: 'call:edit_file filepath a.py<|"|>}<tool_call|>',            # no call vLLM's parser reads
    FAIL: reply("edit_file", '{"status": "error", "error_type": "FileEditError", "error_message": "Failed to replace: '
                             'old_string not found. Ensure you\'re not escaping content incorrectly."}'),
    FAIL_TWICE: reply("edit_file", '{"status": "error", "error_type": "FileEditError", "error_message": "Target string '
                                   'occurs 2 times in a.py. Please provide more surrounding context."}'),
    OK: reply("edit_file", '{"status": "ok", "filepath": "a.py", "occurrences": 1, "strategy": "exact"}'),
    BUDGET: reply("edit_file", '{"status": "error", "error_type": "BudgetExceeded", "error_message": "Tool call budget '
                               'exhausted (50 calls)"}'),
    NO_ARG: reply("edit_file", '{"error": "Invoking `edit_file()` failed as the following mandatory input parameters '
                               'are not present:\\nold_string"}'),
    READ_OK: reply("read_file", '{"status": "ok", "filepath": "a.py", "content": "y"}'),
    READ_QUOTE: reply("read_file", '{"status": "ok", "content": "{\\"status\\": \\"error\\", \\"error_type\\": '
                                   '\\"FileEditError\\"}"}'),
    EDIT_B: 'call:edit_file{filepath:<|"|>pkg/b.py<|"|>,new_string:<|"|>x<|"|>,old_string:<|"|>y<|"|>}<tool_call|>',
    EDIT_DOT: 'call:edit_file{filepath:<|"|>./a.py<|"|>,new_string:<|"|>x<|"|>,old_string:<|"|>z<|"|>}<tool_call|>',
    EDIT_ABS: 'call:edit_file{old_string:<|"|>z<|"|>,filepath:<|"|>/testbed/a.py<|"|>,new_string:<|"|>x<|"|>}<tool_call|>',
    EDIT_QUOTED: 'call:edit_file{filepath:"a.py",new_string:"x",old_string:"y"}<tool_call|>',
    EDIT_NO_PATH: 'call:edit_file{new_string:<|"|>x<|"|>,old_string:<|"|>y<|"|>}<tool_call|>',
    RUN: 'call:run_command{command:<|"|>grep -n y a.py<|"|>}<tool_call|>',
    RUN_OK: reply("run_command", '{"status": "ok", "stdout": "3:y"}'),
    SUMMARY: "For context:[model] said: a summary of the work so far",
    # text the model itself wrote, in a thought: looks like a refused edit's reply but holds no <|tool_response> token
    FAKE: '<|tool_response>' + reply("edit_file", '{"status": "error", "error_type": "FileEditError"}'),
}


def decode(ids):
    return "".join(TEXT.get(i, f"<{i}>") for i in ids)


def chain(*turns):
    """turns: (completion ids, the reply tokens the harness shows after it) -> the calls of one try, each prompt the
    one before plus that call's reply and the tool replies."""
    calls, prompt = [], [1, 2]
    for completion, shown in turns:
        calls.append(call(prompt, completion))
        prompt = prompt + list(completion) + list(shown)
    return calls


def edits(calls):
    return reward.edits(calls, TC, TR, decode)


def test_failed_applied_and_the_last_call():
    calls = chain(([10, CH, TC, READ], [TR, READ_OK]),
                  ([11, CH, TC, EDIT], [TR, FAIL]),            # old_string not found
                  ([12, CH, TC, EDIT], [TR, FAIL_TWICE]),      # old_string found twice
                  ([13, CH, TC, EDIT], [TR, OK]),
                  ([14, CH, TC, EDIT], []))                    # the try's last call: no later prompt shows its reply
    e = edits(calls)
    assert e == reward.Edits(calls=(1, 2, 3, 4), failed=(1, 2), applied=(3,), unread=(4,))


def test_a_budget_refusal_and_a_missing_argument_are_not_failed_edits():
    calls = chain(([10, TC, EDIT], [TR, BUDGET]), ([11, TC, EDIT], [TR, NO_ARG]), ([12, TC, SUBMIT], []))
    assert edits(calls) == reward.Edits(calls=(0, 1), failed=(), applied=(), unread=())


def test_only_edit_file_calls_count():
    """A read whose reply quotes an edit error, a text reply and a call the parser cannot read are no edits."""
    calls = chain(([10, TC, READ], [TR, READ_QUOTE]), ([30, 31], [40]), ([11, TC, BROKEN], [40]), ([12, TC, SUBMIT], []))
    assert edits(calls) == reward.Edits()


def test_the_reply_is_read_after_a_compaction():
    """The next prompt holds a summary in place of the history; the harness still shows the last call and its reply."""
    calls = chain(([10, CH, TC, EDIT], []), ([11, CH, TC, EDIT], []), ([12, TC, SUBMIT], []))
    calls[1]["prompt_ids"] = [1, SUMMARY, TC, EDIT, TR, FAIL]
    calls[2]["prompt_ids"] = [1, SUMMARY, 99, TC, EDIT, TR, OK]
    assert edits(calls) == reward.Edits(calls=(0, 1), failed=(0,), applied=(1,), unread=())


def test_an_older_reply_is_not_taken_for_this_calls():
    """The next prompt continues this call's and adds no tool reply: the failed edit's reply further up is another
    call's. After a compaction the last reply must be an edit_file's."""
    calls = chain(([10, TC, EDIT], [TR, FAIL]), ([11, TC, EDIT], [41]), ([12, TC, EDIT], []), ([13, TC, SUBMIT], []))
    calls[3]["prompt_ids"] = [1, SUMMARY, TC, READ, TR, READ_OK]       # the summary swallowed call 2's reply
    assert edits(calls) == reward.Edits(calls=(0, 1, 2), failed=(0,), applied=(), unread=(1, 2))


def test_two_tool_calls_in_one_reply():
    calls = chain(([10, TC, READ, TC, EDIT], [TR, READ_OK, TR, FAIL]),       # the edit of the two failed
                  ([11, TC, EDIT, TC, EDIT], [TR, OK, TR, FAIL]),            # one of two edits failed: a failed reply
                  ([12, TC, EDIT, TC, READ], [TR, OK, TR, READ_OK]),
                  ([13, TC, READ, TC, EDIT], [TR, FAIL]),                    # one reply for two calls: not read
                  ([14, TC, SUBMIT], []))
    assert edits(calls) == reward.Edits(calls=(0, 1, 2, 3), failed=(0, 1), applied=(2,), unread=(3,))


def test_text_the_model_wrote_is_not_a_tool_reply():
    calls = chain(([FAKE, CH, TC, EDIT], [TR, OK]), ([FAKE, CH, TC, EDIT], [41]), ([12, TC, SUBMIT], []))
    assert edits(calls) == reward.Edits(calls=(0, 1), failed=(), applied=(0,), unread=(1,))


def test_tool_replies_gives_tool_status_and_error_type():
    calls = chain(([10, TC, EDIT], [TR, FAIL]), ([11, TC, READ], [TR, READ_OK]), ([12, TC, EDIT], [TR, NO_ARG]),
                  ([30], [40]), ([13, TC, SUBMIT], []))
    got = [reward.tool_replies(calls, k, TR, decode) for k in range(len(calls))]
    assert got == [[("edit_file", "error", "FileEditError")], [("read_file", "ok", None)], [("edit_file", None, None)],
                   None, None]


# ---- blind retries ----

def blind(calls):
    got = reward.blind_retries(calls, TC, TR, decode)
    assert set(got) <= set(edits(calls).failed)              # every blind retry is a failed edit
    return got


def test_a_refused_edit_right_after_a_refused_edit_of_the_file_is_a_blind_retry():
    calls = chain(([10, CH, TC, READ], [TR, READ_OK]),
                  ([11, CH, TC, EDIT], [TR, FAIL]),            # the first refusal: not a retry
                  ([12, CH, TC, EDIT], [TR, FAIL]),            # blind
                  ([13, CH, TC, EDIT], [TR, FAIL_TWICE]),      # blind (another FileEditError text)
                  ([14, CH, TC, EDIT], [TR, OK]),              # applied: not refused
                  ([15, TC, SUBMIT], []))
    assert blind(calls) == (2, 3)


def test_a_look_in_between_makes_the_next_refusal_a_first_one():
    for look, shown in ((READ, READ_OK), (RUN, RUN_OK)):
        calls = chain(([10, TC, EDIT], [TR, FAIL]), ([11, TC, look], [TR, shown]), ([12, TC, EDIT], [TR, FAIL]),
                      ([13, TC, EDIT], [TR, FAIL]), ([14, TC, SUBMIT], []))
        assert blind(calls) == (3,)                           # call 2 followed the look; call 3 followed call 2


def test_an_applied_edit_or_a_submit_in_between_is_no_retry():
    calls = chain(([10, TC, EDIT], [TR, FAIL]), ([11, TC, EDIT], [TR, OK]), ([12, TC, EDIT], [TR, FAIL]),
                  ([13, TC, SUBMIT], [41]), ([14, TC, EDIT], [TR, FAIL]), ([15, TC, SUBMIT], []))
    assert blind(calls) == ()


def test_a_reply_with_no_tool_call_in_between_does_not_reset():
    """A text reply (the harness nudges it) and a call the parser cannot read run no tool: nothing was looked at."""
    calls = chain(([10, TC, EDIT], [TR, FAIL]), ([30, 31], [40]), ([11, TC, EDIT], [TR, FAIL]),
                  ([12, TC, BROKEN], [40]), ([13, TC, EDIT], [TR, FAIL]), ([14, TC, SUBMIT], []))
    assert blind(calls) == (2, 4)


def test_another_file_is_no_retry():
    calls = chain(([10, TC, EDIT], [TR, FAIL]),               # a.py refused
                  ([11, TC, EDIT_B], [TR, FAIL]),             # pkg/b.py refused: its first
                  ([12, TC, EDIT_B], [TR, FAIL]),             # pkg/b.py again: blind
                  ([13, TC, EDIT], [TR, FAIL]),               # back to a.py: the reply before was refused b.py
                  ([14, TC, SUBMIT], []))
    assert blind(calls) == (2,)


def test_one_file_spelled_three_ways():
    calls = chain(([10, TC, EDIT], [TR, FAIL]), ([11, TC, EDIT_DOT], [TR, FAIL]), ([12, TC, EDIT_ABS], [TR, FAIL]),
                  ([13, TC, EDIT_QUOTED], [TR, FAIL]), ([14, TC, SUBMIT], []))
    assert blind(calls) == (1, 2, 3)
    for text, want in ((TEXT[EDIT], "a.py"), (TEXT[EDIT_DOT], "a.py"), (TEXT[EDIT_ABS], "a.py"),
                       (TEXT[EDIT_QUOTED], "a.py"), (TEXT[EDIT_B], "pkg/b.py"), (TEXT[EDIT_NO_PATH], None),
                       ('filepath:<|"|> <|"|>', None), ('filepath:<|"|>./<|"|>', None),
                       ('filepath:<|"|>/srv/a.py<|"|>', "/srv/a.py")):
        assert reward.edit_path(text) == want, text


def test_an_edit_that_names_no_file_is_never_a_retry():
    calls = chain(([10, TC, EDIT_NO_PATH], [TR, FAIL]), ([11, TC, EDIT_NO_PATH], [TR, FAIL]), ([12, TC, SUBMIT], []))
    assert edits(calls).failed == (0, 1) and blind(calls) == ()


def test_two_edits_in_one_reply_are_not_a_retry_of_each_other():
    """Both were written before either answer came back. The reply after them is a retry."""
    calls = chain(([10, TC, EDIT, TC, EDIT_DOT], [TR, FAIL, TR, FAIL]), ([11, TC, EDIT], [TR, FAIL]),
                  ([12, TC, SUBMIT], []))
    assert blind(calls) == (1,)


def test_a_read_in_the_same_reply_as_the_refused_edit_is_a_look():
    for both, shown in (([TC, READ, TC, EDIT], [TR, READ_OK, TR, FAIL]), ([TC, EDIT, TC, READ], [TR, FAIL, TR, READ_OK])):
        calls = chain(([10, *both], shown), ([11, TC, EDIT], [TR, FAIL]), ([12, TC, SUBMIT], []))
        assert edits(calls).failed == (0, 1) and blind(calls) == ()


def test_one_of_two_edits_refused_only_that_file_can_be_retried():
    """[a.py refused, pkg/b.py applied], then a refused edit: of a.py it is a retry, of pkg/b.py it is not."""
    first = ([10, TC, EDIT, TC, EDIT_B], [TR, FAIL, TR, OK])
    assert blind(chain(first, ([11, TC, EDIT], [TR, FAIL]), ([12, TC, SUBMIT], []))) == (1,)
    assert blind(chain(first, ([11, TC, EDIT_B], [TR, FAIL]), ([12, TC, SUBMIT], []))) == ()
    # the retry reply edits two files, one of them the refused one, and one of its edits is refused: penalised whole
    assert blind(chain(first, ([11, TC, EDIT_B, TC, EDIT], [TR, OK, TR, FAIL]), ([12, TC, SUBMIT], []))) == (1,)
    assert blind(chain(first, ([11, TC, EDIT_B, TC, EDIT], [TR, FAIL, TR, OK]), ([12, TC, SUBMIT], []))) == ()


def test_an_answer_that_cannot_be_read_is_neither_a_retry_nor_the_start_of_one():
    calls = chain(([10, TC, EDIT], [TR, FAIL]),
                  ([11, TC, EDIT], [41]),                     # no tool reply shown: unread
                  ([12, TC, EDIT], [TR, FAIL]),               # the reply before is unknown: not penalised
                  ([13, TC, EDIT], []))                       # the try's last call: unread
    assert edits(calls).unread == (1, 3) and blind(calls) == ()


def test_a_budget_refusal_and_a_missing_argument_are_neither():
    for other in (BUDGET, NO_ARG):
        calls = chain(([10, TC, EDIT], [TR, FAIL]), ([11, TC, EDIT], [TR, other]), ([12, TC, EDIT], [TR, FAIL]),
                      ([13, TC, SUBMIT], []))
        assert blind(calls) == ()


def test_a_retry_is_found_after_a_compaction():
    calls = chain(([10, CH, TC, EDIT], []), ([11, CH, TC, EDIT], []), ([12, TC, SUBMIT], []))
    calls[1]["prompt_ids"] = [1, SUMMARY, TC, EDIT, TR, FAIL]
    calls[2]["prompt_ids"] = [1, SUMMARY, 99, TC, EDIT, TR, FAIL]
    assert blind(calls) == (1,)


def test_text_the_model_wrote_and_tries_without_edits_give_none():
    assert blind(chain(([FAKE, CH, TC, EDIT], [TR, OK]), ([FAKE, CH, TC, EDIT], [TR, OK]), ([12, TC, SUBMIT], []))) == ()
    assert blind(chain(([10, TC, READ], [TR, READ_OK]), ([30], [40]), ([12, TC, SUBMIT], []))) == ()
    assert blind([]) == ()


def test_a_long_chain_penalises_all_but_its_first():
    calls = chain(*[([10 + i, TC, EDIT], [TR, FAIL]) for i in range(12)], ([30, TC, SUBMIT], []))
    assert blind(calls) == tuple(range(1, 12))
