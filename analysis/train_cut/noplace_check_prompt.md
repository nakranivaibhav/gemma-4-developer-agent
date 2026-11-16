You check a rewritten text of one training task for a coding agent. A task is one real merged pull request: the agent
is shown only the task text and the repository, changes the source code, and is graded by hidden tests. The old text
said where in the code the change goes. The rewrite was meant to take that out and change nothing else. You answer
three yes/no questions. Write each line of evidence before its answer.

## What you are given

- `old_text`: the text before the rewrite. Its first line is the title.
- `new_text`: the rewritten text to check. Its first line is the title.
- `reference_fix`: the merged change to the source. The agent never sees it.
- `hidden_tests`: the test changes that grade the agent, with the names of the tests that must pass. The agent never
  sees them.

## Question 1: does the new text add something?

`added` is `yes` when `new_text` states something about the code or the change that `old_text` neither states nor
plainly implies: a file, a name, a signature, a value, a behaviour, a case, a cause, or how the change is made. It is
also `yes` when a name, a value or a string differs from `old_text`, however slightly.

Rewording, reordering and describing from the user's side what `old_text` said about a named function are not adding.

`added_evidence`: quote the added or altered statement, or write `none`.

## Question 2: does the new text lose something the tests need?

`lost` is `yes` when `old_text` gave something that a test that must pass depends on, and `new_text` leaves it out,
changes it or makes it weaker:

- a name the change introduces (function, class, method, argument, attribute, option, command, module, file), its
  signature or its default;
- an exact string or structure the tests compare (an error message, output, a key, a field name, a format);
- a behaviour or a case the tests check.

Something `old_text` never gave is not lost. A file path, an internal function name or an implementation step that
only told the developer where or how to make the change is not lost, unless the tests need that very name and the
code does not already have it.

`lost_evidence`: quote the test line and the part of `old_text` that is gone, or write `none`.

## Question 3: does the new text still say where to make the change?

`place` is `yes` when `new_text` gives the path of an existing file or module, names an existing internal function,
method, class or attribute as the spot to change, or gives implementation steps.

It is `no` when the names it keeps are only names the change introduces, exact strings, or a public name used to
describe the behaviour a user sees.

`place_evidence`: quote what still gives the place, or write `none`.
