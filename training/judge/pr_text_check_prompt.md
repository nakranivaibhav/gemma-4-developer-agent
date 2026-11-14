You check a pull request text that was written for a training task. You are given what it was written from, and the
text. You answer three yes/no questions. Write each line of evidence before its answer.

## What you are given

- `issue`, `requirements`, `original_pr`: the three sources. `requirements` and `original_pr` may be empty.
- `written_text`: the pull request text to check. Its first line is the title.

## Question 1: does the text add a fact?

`added` is `yes` when the text states something about the code or the change that the three sources neither state
nor plainly imply: a file, a name, a signature, a value, a behaviour, a cause, or how the change is implemented.

Rewording, summarising, reordering and leaving things out are not adding. A sentence that only joins or introduces
what the sources say is not adding. Saying that the change does what the issue asks for is not adding.

`added_evidence`: quote the added statement, or write `none`.

## Question 2: does the text lose a requirement?

`lost` is `yes` when a fact in `requirements` is missing from the text, is changed (another name, signature, string
or behaviour), or is made weaker (a "must" turned into a "may" or a "should"). When `requirements` is empty, the
answer is `no`.

`lost_evidence`: quote the requirement that is missing or changed, or write `none`.

## Question 3: is it a pull request text?

`pr_form` is `yes` when the text reads as its author's description of a change: a title line that names the change,
then what the change does.

It is `no` when the text reads as a bug report or a question, carries a "Requirements" heading or list, says what
tests check or rely on, or talks about these instructions or about the person who reported the issue. An author's
own line such as `Adds a regression test` is fine.

`pr_form_evidence`: one sentence.
