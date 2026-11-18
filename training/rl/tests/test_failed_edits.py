"""Failed edits (reward.edits, reward.py doc): an edit_file call the tool refused with a FileEditError is found from
the captured calls alone, by the tool reply the next call's prompt shows. Synthetic ids; e4b_small1's real tries are
checked against their traces in docs/fast_step.md (2026-11-18)."""
from training.rl import reward
from training.rl.tests.conftest import CH, call

TC, TR = 900, 950                                   # <|tool_call>, <|tool_response>
EDIT, READ, SUBMIT, BROKEN = 901, 902, 903, 904     # the calls a reply can hold
FAIL, OK, BUDGET, NO_ARG, READ_OK, READ_QUOTE, FAIL_TWICE = 960, 961, 962, 963, 964, 965, 966
SUMMARY, FAKE = 77, 78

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
