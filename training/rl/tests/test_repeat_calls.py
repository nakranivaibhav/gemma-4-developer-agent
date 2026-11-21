"""Repeated tool calls (reward.repeat_calls, its doc): which replies only repeat tool calls the model already made
and can still see the answers to. Synthetic ids, the calls and replies of test_failed_edits.py; one test per case of
the rule.

    CUDA_VISIBLE_DEVICES="" envs/verl/bin/python -m pytest training/rl/tests/test_repeat_calls.py -q
"""
from training.rl import reward
from training.rl.tests.conftest import CH, call
from training.rl.tests.test_failed_edits import (BROKEN, EDIT, EDIT_B, FAIL, OK, READ, READ_OK, RUN, RUN_OK, SUBMIT,
                                                 SUMMARY, TC, TR, chain, decode)

READ_A = ([10, CH, TC, READ], [TR, READ_OK])
RUN_A = ([11, CH, TC, RUN], [TR, RUN_OK])


def repeats(calls):
    return reward.repeat_calls(calls, TC, TR, decode)


def test_the_first_repeat_and_the_later_ones():
    assert repeats(chain(READ_A, RUN_A, READ_A, READ_A, RUN_A, READ_A)) == ((2, 4), (3, 5))


def test_a_write_that_worked_starts_the_count_again():
    calls = chain(READ_A, RUN_A, ([12, CH, TC, EDIT], [TR, OK]), READ_A, RUN_A, READ_A)
    assert repeats(calls) == ((5,), ())


def test_a_refused_edit_does_not_and_sent_again_it_is_a_repeat():
    refused = ([12, CH, TC, EDIT], [TR, FAIL])
    assert repeats(chain(READ_A, refused, READ_A, refused, refused)) == ((2, 3), (4,))


def test_a_write_whose_answer_cannot_be_read_counts_as_one_that_worked():
    assert repeats(chain(READ_A, ([12, CH, TC, EDIT], []), READ_A)) == ((), ())


def test_one_new_call_in_the_reply_makes_it_no_repeat():
    both = ([13, CH, TC, READ, TC, RUN], [TR, READ_OK, TR, RUN_OK])
    assert repeats(chain(READ_A, both, both)) == ((2,), ())           # call 1 holds a new run_command
    other_file = ([14, CH, TC, EDIT_B, TC, READ], [TR, FAIL, TR, READ_OK])
    assert repeats(chain(READ_A, other_file)) == ((), ())


def test_submit_patch_and_replies_without_a_tool_call_are_skipped():
    submit = ([15, CH, TC, SUBMIT], [])
    text, broken = ([16, CH, 17], []), ([18, CH, TC, BROKEN], [])
    assert repeats(chain(submit, submit, text, text, broken, broken, READ_A, submit, text, READ_A)) == ((9,), ())
    with_submit = ([19, CH, TC, READ, TC, SUBMIT], [TR, READ_OK])     # the read is what counts
    assert repeats(chain(READ_A, with_submit)) == ((1,), ())


def test_a_history_summary_starts_the_count_again():
    calls = chain(READ_A, READ_A)
    summary = [1, 2, SUMMARY]                                         # the next prompt does not continue the last one
    calls.append(call(summary, READ_A[0]))
    calls.append(call(summary + READ_A[0] + READ_A[1], READ_A[0]))
    assert repeats(calls) == ((1, 3), ())


def test_arguments_are_compared_whole():
    assert repeats(chain(([10, CH, TC, EDIT], [TR, FAIL]), ([10, CH, TC, EDIT_B], [TR, FAIL]))) == ((), ())
