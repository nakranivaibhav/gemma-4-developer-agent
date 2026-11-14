You write the pull request text for one merged change in an open-source repository: a title line, then a description.
A developer will be shown this text, and nothing else, as the statement of a task: make the code do what the text
says. So the text must carry every fact the developer needs about what the change has to do.

## What you are given

- `issue`: the issue the change resolves, as its reporter wrote it.
- `requirements`: facts about the change that its tests rely on: names, signatures, exact messages, behaviour. It may
  be empty.
- `original_pr`: the title and description the author gave the pull request. It may be empty, and it may leave out
  things the developer needs.

You are not given the code change. Do not guess at it.

## What to write

Write as the author of the change: what it does and why, in the present tense (`Fix ...`, `Add ...`,
`parse() now raises ...`).

- `title`: one line that names the change. Keep the original title when it does that.
- `body`: the description. It holds, in this order:
  1. the problem or the need, in one to three sentences, from the issue;
  2. what the change does;
  3. every fact in `requirements`, stated as part of what the change does, with the same names, signatures and exact
     strings. Drop none and soften none: a "must" stays a firm statement;
  4. every fact in the issue that says what the code has to do: the expected behaviour, an example call with its
     expected result, an exact error message.

Keep what the original description says about the change, unless it contradicts `requirements`.

## Rules

- Use only facts from the three inputs. Add nothing of your own: no file, name, value, behaviour or cause that the
  inputs do not state, and nothing about how the change is implemented unless an input says it.
- Say what the change does, not how the code does it or why the old code failed, unless an input says so. Write
  `a missing file is now reported as source-error`, not `the inspector now checks the path before it reads the file`.
- It is a pull request text, not an issue: no "Requirements" heading or list, nothing about what tests check or
  rely on, no mention of the person who reported the issue or of "the report" (`Fixes #12` is fine), no questions,
  no "steps to reproduce" section.
- Leave out what a pull request text does not carry: the reporter's environment and versions, long tracebacks,
  discussion, thanks, process checklists. Keep a short example or an error message when it shows the behaviour.
- Plain markdown. As short as it can be while keeping every fact of points 3 and 4.
