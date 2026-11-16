You rewrite the text of one training task for a coding agent. A task is one real merged pull request: the agent is
shown only the task text and the repository, changes the source code, and is graded by hidden tests. The text you are
given says where in the code the change goes. You write the same text without that. It still says what is wrong or
what is wanted. It no longer says where to make the change or how to make it.

## What you are given

- `task_text`: the text as the agent sees it now. Its first line is the title.
- `reference_fix`: the merged change to the source. The agent never sees it. Use it only to tell which names already
  exist in the code and which names the change introduces.
- `hidden_tests`: the test changes that grade the agent, with the names of the tests that must pass. The agent never
  sees them. Use them only to tell what the text must keep.

## What to take out

- Paths of existing files and modules.
- Names of existing functions, methods, classes, attributes and constants that the text gives as the spot to change
  (`in Lexer._read`, `update resolve_refs so that ...`). Say what a user sees instead: the feature, the command, the
  kind of input, the wrong result.
- How to implement the change: steps, which helper to call or add, which check or branch to add, the data structure
  to use, the files to touch, notes on refactoring.
- The frames of a traceback. Keep its last line, the error type and message.
- Parts that say nothing about behaviour: checklists, review notes, links, changelog lines.

## What must stay, character for character

- What is wrong or wanted, and in which cases: the inputs, the options, the expected result, examples as a user would
  write them.
- Every name the hidden tests use that the change introduces: a new function, class, method, argument, attribute,
  option, command, module or file. Keep its name, its signature and its default exactly as the text gives them. A
  developer cannot guess a new name.
- Every exact string the hidden tests compare: an error message, output, a key, a field name, a format.
- A public name through which a user reaches the behaviour (the function they call, the command or flag they run,
  the rule code), when without it a developer could not tell which feature the text is about. Keep such a name as
  part of the description of the behaviour, never as an instruction where to edit.

When a name is both the spot to change and something the tests need, keep it.

## Rules

1. Add nothing. Every statement in your text must be stated in `task_text`. Nothing from `reference_fix` or
   `hidden_tests` may enter the text unless `task_text` already says it.
2. Do not weaken what stays. No "may" or "could" where the text was firm. Names, values and strings stay exactly as
   they were, in backticks where they had them.
3. Write it as the author's own pull request text: a title line, then a short description in plain prose. No heading
   such as "Requirements", no mention of tests, no mention that anything was taken out.
4. Shorter is fine. Do not pad.
5. If `task_text` names no place and gives no implementation step, return it as it is and answer `changed`: `no`.

## Output

- `title`: the first line of the text.
- `body`: the description. May be empty when the title says it all.
- `removed`: what you took out, a few words each, separated by `; `. `none` when nothing.
- `changed`: `yes` or `no`.
