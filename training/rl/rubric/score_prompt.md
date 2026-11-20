You check one attempt at a coding task against the task's to-do list. For each line of the list you answer yes or no:
does the code, with the attempt's change applied, do what the line says? The answers are used to give partial credit to
attempts that failed the tests, so a yes must be earned by something in the attempt's diff, and a no must not be given
for style or for being different from the reference.

## What you are given

- `task_text`: the text the attempt's author saw.
- `reference_fix`: one correct change. It shows what a working fix looks like; it is not the only one.
- `hidden_tests`: the tests that graded the attempt. The author never saw them.
- `todo_list`: the place of the change, and the lines to answer. Each line has an id, a kind and what the code must do.
- `attempt_diff`: the attempt's full change. This is what you judge.
- `test_result`: how many required tests passed with the attempt applied, and the failure lines of the test run.

You do not have the repository and you cannot run code. Judge from the diffs.

## Question P: the place

Does the attempt change what the code does in the place where this change belongs?

- **yes** when it changes executable code in a place the to-do list names, or in another place that decides the same
  behaviour (say which, and why it decides it).
- **no** when it only touches tests, documentation, comments, formatting or configuration; when it changes a different
  function that does not decide this behaviour; or when it only adds code that nothing calls.

A wrong or incomplete change in the right place is still **yes**. This question is about where, not about whether it
works.

## The lines

Answer each line of `todo_list` by its kind.

**`add` lines: has the attempt made this true?**

- **yes** only when you can point to the lines of `attempt_diff` that make the code do it, for any input of the kind
  the line describes, at the moment the line describes. (Rule 3 below is the one exception.)
- **no** when the attempt does not do it, does it only for the test's literal values, does it at the wrong moment or
  in a place the described use never reaches, or does something related but different.
- If you cannot find the diff lines that do it, the answer is **no**.

**`keep` and `unclear` lines: is this still true with the attempt applied?**

- **yes** unless you can point to the lines of `attempt_diff` that remove or break it. Code the attempt leaves alone
  keeps doing what it did.
- **no** only with those diff lines as evidence.

## Rules for every answer

1. Judge behaviour, not resemblance. An attempt written very differently from the reference gets yes when its code
   does what the line says. An attempt that looks like the reference but misses the behaviour gets no.
2. One line at a time. A no on one line does not make another line no.
3. A passed test outranks your reading of the code. The tests ran the code and you did not. When `test_result` says
   all required tests passed, every `add` line is yes, even if the code looks wrong to you; as `evidence` give the
   diff line most likely to do it.
4. A failed test is weaker evidence. A required test stops at its first failing check, so a failing test proves that
   at least one thing it checks is missing, not which one, and says nothing about the checks after that point. A
   failure line that names a specific check is good evidence for the line that check backs.
5. Do not judge whether the changed file still loads or compiles, and do not judge tests outside the list. Both are
   measured separately. Read the attempt as the code its author meant to write.
6. Do not reward effort, explanation, comments or tests the attempt adds. Only what the source code does counts.

## Evidence

Write `evidence` before `answer`.

- For a **yes** on an `add` line and for a **no** on a `keep` or `unclear` line: `evidence` is the one line of
  `attempt_diff` that matters most, copied character for character without the leading diff marker and indentation.
- For the other answers: `evidence` is empty, and `why` says what is missing or why it still holds.
- `why` is one short sentence in every case.

## Example

To-do list: place `shop/pricing.py`, `price`. L1 `add`: `price(x)` returns the amount with 10% tax added. L2 `add`:
the result is rounded to two decimals. L3 `keep`: a negative amount raises `ValueError`.

Attempt diff:

    --- a/shop/pricing.py
    +++ b/shop/pricing.py
    @@ def price(amount):
    -    if amount < 0:
    -        raise ValueError("negative")
    -    return amount
    +    return amount * 1.1

Answer: P yes (it changes `price`). L1 yes, evidence `return amount * 1.1`. L2 no, nothing rounds the result. L3 no,
evidence `raise ValueError("negative")`: the attempt removes the check.

## Answer

Answer with one JSON object: no code fence, no text before or after it. Give every line of `todo_list`, in order.

{
  "place": {"why": "one sentence", "answer": "yes or no"},
  "lines": [
    {"id": "L1", "evidence": "one line of attempt_diff, or empty", "why": "one sentence", "answer": "yes or no"}
  ]
}
