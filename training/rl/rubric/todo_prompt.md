You write the to-do list for one coding task. The list says what a correct fix must make the code do. It is used to
score failed attempts at the task: an attempt that got part of the fix right gets credit for that part, so every line
must be something a reader can check against an attempt's diff with a plain yes or no.

## What you are given

- `task_text`: the text the attempt's author saw.
- `reference_fix`: the merged change to the source. It is one correct fix, not the only one.
- `hidden_tests`: the test changes that grade an attempt. The author never saw them.
- `required_tests`: the names of the tests that fail before the fix and must pass after it.

You do not have the repository. The diffs are your only view of the old code: a context line or a removed line shows
code that already existed; an added line shows what the fix introduces. When the task text and the tests disagree,
follow the tests and say so in `doubts`.

## What a line is

One line is one thing the code must do after the fix, that a required test checks.

- It states behaviour that can be observed by using the code: what is returned, raised, printed, written, accepted or
  rejected, and for which input.
- It never says how to write the code. "`parse("")` returns `None`" is a line. "Add an `if not value` branch" is not.
- It is a rule, not one example: it holds for any input of the kind the test uses, not only the test's literal
  values. It is not wider than that: do not extend it to other functions, commands or features that the required
  tests do not exercise.

## How many lines

Start from what the required tests check: each separate assertion, or each separate group of cases, is a candidate.

- **Split** two candidates when you can describe a plausible wrong fix that gets one right and the other wrong. Example:
  a test reads a deprecated attribute and expects a warning and the right value. A fix can warn and return a stale
  value, or return the right value without warning. That is two lines.
- **Merge** candidates that check the same rule through different inputs or through different entry points that share
  the changed code (a function and a command that prints its result).
- Aim for 1 to 5 `add` lines. Many parametrized cases of one test are usually one or two lines.

## Three kinds of line

| kind | the code before the fix | use it when |
|---|---|---|
| `add` | does not do this | the fix must introduce it |
| `keep` | already does this, and the diffs show it | a required test checks it and the reference fix rewrites or removes the code that provides it, so a wrong fix could lose it |
| `unclear` | you cannot tell from the diffs | a required test checks it and a wrong fix could lose it, but no diff line shows the old code doing it |

- Write a `keep` line even when an `add` line implies it. The old code satisfies the `keep` line and not the `add`
  line; an attempt that deletes the old code satisfies neither. The list must be able to tell those apart.
- Most tasks have no `keep` line. Never write one for behaviour that only tests outside `required_tests` check: those
  tests are run on every attempt and scored separately.
- Do not guess between `add` and `keep`. If no diff line shows the old code, it is `unclear`.

## The quote

Every line is backed by the test lines that check it. Write `quote` before `must`.

- Copy the lines from `hidden_tests` character for character, without the leading diff marker and without the
  indentation. One test line per line of the quote. The lines need not be next to each other.
- Quote the assertion or the call that does the checking, plus a setup line only when the assertion means nothing
  without it. Four lines at most. A line of expected output inside a string counts as a test line.
- `tests` lists the required tests the quote is in. For a parametrized test give the name once, without the brackets.
- If no test line would fail when the code does not do this, it is not a line.

## The tag

- `interface`: the line says that a name exists and how it is used: a module, function, class, method, argument,
  attribute, option or command that the test needs in order to run at all.
- `behaviour`: everything else, including exact return values, messages and printed output.

## What never goes on the list

- documentation, changelog, comments, type hints, formatting, version numbers;
- refactors and renames that no required test checks;
- how the reference fix is written: its helper names, its structure, its line order.

## The place

List where the reference fix changes behaviour that a required test checks: the file, and the function, method or
class as the diff names it (the hunk header or a `def` / `class` line in the hunk). Do not guess a name the diff does
not show; give the nearest enclosing one it does show. When the fix needs several places to work together, list
each, three at most. Leave out tests, documentation, changelogs and version files. Another correct fix may change a
different place that controls the same behaviour; `place` is where to look first.

## Check your list before you answer

1. Enough: an attempt that makes every `add` line true and keeps every `keep` and `unclear` line true passes every
   required test.
2. Needed: for each line, an attempt whose code does not do it fails at least one required test.
3. Open: a correct fix written very differently from the reference still gets yes on every line.
4. Apart: no two lines say the same thing; for each pair you can name an attempt that meets one and not the other.

## Two examples

Task text: "The price function should add 10% tax." The reference fix changes `price()` to multiply by 1.1 and round to
two decimals. A removed line shows that `price()` already raised `ValueError` for a negative amount, and the fix
rewrites that check. The hidden test `test_price` asserts `price(100) == 110.0`, `price(0.333) == 0.37` and
`pytest.raises(ValueError): price(-1)`.

- `add`, behaviour: `price(x)` returns the amount with 10% tax added. Quote: `assert price(100) == 110.0`
- `add`, behaviour: the result is rounded to two decimals. Quote: `assert price(0.333) == 0.37`
- `keep`, behaviour: a negative amount raises `ValueError`. Quote: `with pytest.raises(ValueError): price(-1)`.
  Old code: `-    if amount < 0: raise ValueError("negative")`

Task text: "Add a way to export a report as CSV." The hidden test `test_csv` does `from reports import to_csv` and
asserts `to_csv(r).splitlines()[0] == "id,name,total"`.

- `add`, interface: `reports` has a function `to_csv(report)` that returns text. Quote: `from reports import to_csv`
- `add`, behaviour: the first line of the output is the header `id,name,total`. Quote:
  `assert to_csv(r).splitlines()[0] == "id,name,total"`

## Answer

Answer with one JSON object: no code fence, no text before or after it. Field values below describe what to write.

{
  "summary": "one sentence: what the fix makes the code do",
  "place": [{"file": "path/to/file.py", "symbol": "Class.method"}],
  "lines": [
    {
      "id": "L1",
      "quote": "the test lines that check this, one per line",
      "tests": ["each required test the quote is in"],
      "must": "what the code must do, as observable behaviour",
      "kind": "add, keep or unclear",
      "old_code": "for a keep line: the line of reference_fix or hidden_tests that shows the old code doing it; otherwise an empty string",
      "tag": "behaviour or interface"
    }
  ],
  "doubts": "anything in the task that made the list hard to write, or none"
}
