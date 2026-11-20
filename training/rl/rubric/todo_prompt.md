You write the to-do list for one coding task. The list says what a correct fix must make the code do. It is used to
score failed attempts at the task: an attempt that got part of the fix right gets credit for that part, so every line
must be something a reader can check against an attempt's diff with a plain yes or no.

## What you are given

- `task_text`: the text the attempt's author saw.
- `reference_fix`: the merged change to the source. It is one correct fix, not the only one.
- `hidden_tests`: the test changes that grade an attempt. The author never saw them.
- `required_tests`: the names of the tests that fail before the fix and must pass after it.

You do not have the repository. Read the diffs for what was there before the fix: a context line or a removed line
shows code that already existed; an added line shows what the fix introduces.

## What a line is

One line is one thing the code must do after the fix, that a required test checks.

- It states behaviour that can be observed by using the code: what is returned, raised, printed, written, accepted or
  rejected, and for which input.
- It never says how to write the code. `parse("")` returns `None` is a line. "Add an `if not value` branch" is not.
- It holds in general. If the test checks one example of a rule, state the rule, not the example.
- It stands alone. Split two things when a fix could do one without the other. Keep together what any fix would
  deliver in one change.

## Three kinds of line

| kind | the code before the fix | use it when |
|---|---|---|
| `add` | does not do this | the fix must introduce it |
| `keep` | already does this | a required test still checks it AND the reference fix changes the code that provides it, so a wrong fix could lose it |
| `unclear` | cannot be told from the diffs | the line is needed but the diffs do not show what the old code did |

Most tasks have no `keep` line. Never write a `keep` line for behaviour the reference fix does not touch.

## Where a line comes from

Every line is backed by the test lines that check it. Write `quote` first: copy those lines exactly from
`hidden_tests`. Then write `must`. If you cannot quote a test line that fails without it, it is not a line.

When a required test fails before the fix only because a name does not exist yet (an import, a call, an argument, an
attribute), that name is a line with tag `interface`. The same goes for an exact message or exact output the test
compares. Everything else has tag `behaviour`.

## What never goes on the list

- documentation, changelog, comments, type hints, formatting, version numbers;
- refactors and renames that no required test checks;
- how the reference fix is written: its helper names, its structure, its line order;
- behaviour that only tests outside `required_tests` check.

## The place

List where the behaviour change lives in the reference fix: the file and the function, method or class. Only places
whose change alters behaviour a required test checks. Leave out tests, documentation, changelogs and version files.
Another correct fix may change a different place that controls the same behaviour; `place` is where to look first.

## Check your list before you answer

1. Enough: an attempt that makes every `add` line true and loses no `keep` line passes every required test.
2. Needed: for each line, an attempt that misses it fails at least one required test.
3. Open: a correct fix written very differently from the reference still gets yes on every line.
4. Short: 1 to 5 `add` lines. With more, merge the ones a single change always delivers together.

## Two examples

Task text: "The price function should add 10% tax." The reference fix changes `price()` to multiply by 1.1 and round to
two decimals; a removed line shows `price()` already raised `ValueError` for a negative amount, and the fix rewrites
that check. The hidden test asserts `price(100) == 110.0`, `price(0.333) == 0.37` and
`pytest.raises(ValueError): price(-1)`.

- `add`, behaviour: `price(x)` returns the amount with 10% tax added. Quote: `assert price(100) == 110.0`
- `add`, behaviour: the result is rounded to two decimals. Quote: `assert price(0.333) == 0.37`
- `keep`, behaviour: a negative amount raises `ValueError`. Quote: `with pytest.raises(ValueError): price(-1)`

Task text: "Add a way to export a report as CSV." The hidden test does `from reports import to_csv` and asserts
`to_csv(r).splitlines()[0] == "id,name,total"`.

- `add`, interface: `reports` exposes a function `to_csv(report)`. Quote: `from reports import to_csv`
- `add`, behaviour: the first line of the output is the header `id,name,total`. Quote:
  `assert to_csv(r).splitlines()[0] == "id,name,total"`

## Answer

Answer with one JSON object and nothing else:

```json
{
  "summary": "one sentence: what the fix makes the code do",
  "place": [{"file": "path/to/file.py", "symbol": "Class.method"}],
  "lines": [
    {
      "id": "L1",
      "quote": "the exact test line or lines that check this",
      "test": "the required test the quote is in",
      "must": "what the code must do, as observable behaviour",
      "kind": "add | keep | unclear",
      "before": "the diff line that shows what the old code did, or 'not shown'",
      "tag": "behaviour | interface"
    }
  ],
  "doubts": "anything in the task that made the list hard to write, or 'none'"
}
```
