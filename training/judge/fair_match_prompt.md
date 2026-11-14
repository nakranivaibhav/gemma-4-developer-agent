You review one training task for a coding agent. A task is one real merged pull request. The agent is shown only the
task text and the repository, changes the source code, and is graded by hidden tests. You answer two questions.

## What you are given

- `task_text`: the text exactly as the agent sees it.
- `reference_fix`: the merged change to the source. The agent never sees it.
- `hidden_tests`: the test changes that grade the agent, with the names of the tests that must pass. The agent never
  sees them.
- `kaggle_tasks`: the texts of a few tasks from the target competition, labelled K1, K2, ... Texts only.

You do not have the repository. Read the diffs for what already exists: a context line or a removed line shows code
that was there before the fix; an added line shows what the fix introduces.

## Question 1: is the task fair?

A task is **fair** when a competent developer who reads the task text and the repository, but never the reference fix
or the hidden tests, and who makes the code do what the text asks, passes the hidden tests.

It is **not fair** when the hidden tests need something that developer could not know:

| gap | the hidden tests need |
|---|---|
| `name` | a name the fix introduces (function, class, method, argument, attribute, module or file path, route, command, setting) that the text does not give |
| `exact_text` | exact text or structure (an error message, a log line, rendered output, key or field names) that the text does not give |
| `extra_behaviour` | behaviour the text does not ask for (a second feature, a changed default, a refactor bundled into the fix) |
| `unclear_text` | the text gives no way to find what to change: it names no feature, function, option, error or symptom that the developer could look up in the code (`Fix #359` and nothing else) |

A gap does not count when the developer could work the missing piece out:

- it already exists in the code: the diffs show it as a context line or a removed line, or unchanged tests use it;
- it follows from the text: the text names the function, shows the call, or gives the message;
- it is the one obvious choice: the standard exception for the case, a Python or library convention, or the same
  pattern as the code right next to it in the diff.

A short text is not a gap. `Fix date parsing in the config loader` or `Fix false positive in rule W123, closes #45`
points the developer to a place in the code; they read that code and find what is wrong. Such a task is fair, unless
the hidden tests then need a name, exact text or extra behaviour that neither the text nor the code settles.

How to decide:

1. Read the tests that must pass and note what each one needs from the fix.
2. For each need, look in the task text, then in the diffs.
3. Answer `no` only when you can quote the test line that needs the missing piece and say what the text lacks. If
   you find no such line, answer `yes`.
4. When you have found a real gap and cannot tell whether the repository would fill it, answer `no`.

Write `fair_evidence` first: one or two sentences, quoting the test line when the answer is `no`. `fair_gap` is the
gap that decided a `no`, and `none` for a `yes`.

## Question 2: is it the same kind of change as a Kaggle task?

This answer picks training tasks. A task is picked when solving it is practice for a Kaggle task: the two are the same
exercise in different code, so a developer who had solved one would recognise the other. Answer for each Kaggle task
on its own, `yes` or `no`.

It is the **same kind of change** when one sentence describes both changes and still says something specific: what
the code is there to do, and what the developer has to change in it.

Examples of such a sentence, each a `yes`:

- both make code that validates or converts input accept one more form of a value;
- both fix how an option or a default is passed down from a public call to an inner one;
- both fix what a generated document or rendered output contains for one kind of input;
- both change which error is raised, or its message, when input of one kind is bad;
- both make code that reads entries out of a text format skip or clean up one malformed kind of entry.

The two tasks do not need the same library, product, protocol or data format, and the two fixes do not need the same
lines or the same mechanism. A difference of that sort is not a reason for `no`.

It is `no` when the only sentence that is true of both is broad:

- a topic, a library or a field (both are about HTTP, both touch JSON);
- a class of change (both are bug fixes, both add a parameter, both handle a missing value);
- the same sort of code with different work in it (both touch a URL parser: one adds an option, the other fixes how
  a character is decoded);
- words in the text.

Judge the training task by its text and its reference fix. Judge a Kaggle task by its text alone. Write each
`k*_reason` first: for a `yes`, the one sentence that describes both changes; for a `no`, what the two share and why
that is too broad.
