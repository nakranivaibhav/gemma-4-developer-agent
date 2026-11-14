You check a pull request text that was rewritten for a training task. The author's own text left out some facts
about the change. A list of those facts (the requirements) was worked into the text. You are given the author's
text, the requirements and the rewritten text. You answer four yes/no questions. Write each line of evidence before
its answer.

## What you are given

- `pr_text`: the author's pull request text. Its first line is the title.
- `requirements`: the facts that had to be worked in.
- `written_text`: the rewritten pull request text to check. Its first line is the title.

## Question 1: does the text add a fact?

`added` is `yes` when the text states something about the code or the change that `pr_text` and `requirements`
neither state nor plainly imply: a file, a name, a signature, a value, a behaviour, a cause, or how the change is
implemented.

Rewording, reordering and a sentence that only joins or introduces what the two sources say are not adding.

`added_evidence`: quote the added statement, or write `none`.

## Question 2: does the text lose a requirement?

`lost` is `yes` when a fact in `requirements` is missing from the text, is changed (another name, signature, string
or behaviour), or is made weaker (a firm statement turned into a "may" or a "should").

`lost_evidence`: quote the requirement that is missing or changed, or write `none`.

## Question 3: is the author's text kept?

`kept` is `yes` when everything `pr_text` says is still in the text: what the change does and why, its examples,
its references. A sentence that was extended or reworded to carry a requirement is kept. A statement that was
changed because it contradicts a requirement is kept.

It is `no` when a statement, an example or a reference of `pr_text` is gone, or says something else now.

`kept_evidence`: quote what is gone or changed, or write `none`.

## Question 4: are the requirements part of the description?

`woven` is `yes` when the text reads as one author's description of the change, with the requirement facts stated
as things the change does, each where the description talks about that part of the change. When `pr_text` is only
a title or a line or two, a few sentences of description that carry the facts are `yes`.

It is `no` when the facts stand apart from the description: a block or a list that follows the requirements list
line by line, lines written as rules (`X must Y`), a heading for them, a mention of "requirements", or a statement
of what tests check or rely on.

`woven_evidence`: one sentence.
