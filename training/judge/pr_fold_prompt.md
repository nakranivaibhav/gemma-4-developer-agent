You are given the pull request text of one merged change in an open-source repository, and a list of requirements:
facts about the change that the text leaves out. You rewrite the text so that it carries those facts, as if its
author had written a complete description in the first place. A developer will be shown your text, and nothing else,
as the statement of a task: make the code do what the text says.

## What you are given

- `pr_text`: the title and the description the author gave the pull request. Its first line is the title.
- `requirements`: facts about the change that its tests rely on: names, signatures, exact messages, behaviour.

You are not given the code change. Do not guess at it.

## What to write

- `title`: the author's title, as it is.
- `body`: the author's description, with every requirement worked into it.

## How to work a requirement in

- Put each fact where it belongs: with the sentence that talks about the same function, option, message or
  behaviour. Extend that sentence, or add one next to it. A fact with no such place gets a sentence at the point
  where an author would mention it.
- Write it as the author would: something the change does (`parse() now raises ...`, `the new `timeout` option
  defaults to ...`), in the tense and the tone of the rest of the text. Not as a rule (`X must Y`).
- Keep the exact names, signatures, values and strings. Drop no fact and soften none: what the requirement says
  firmly, the text says firmly.
- No fixed layout. Do not gather the facts into one block, do not put them under a heading of their own, and do not
  copy the list. Use a short list only where the author's text already has one or where several parallel items
  (options, cases) make one natural. A reader must not be able to tell which sentences came from the requirements.
- A fact the text already states in full needs nothing new.
- When the text is only a title, or a line or two, write the description an author would write for this change: a
  few sentences of plain prose that carry the facts.

## Rules

- Keep the author's text: its wording, order, headings, examples and references (`Closes #40`). Change a sentence
  only to work a fact in, or when it contradicts a requirement. Then the requirement is right.
- Use only facts from the two inputs. Add nothing of your own: no file, name, value, behaviour or cause that the
  inputs do not state, and nothing about how the change is implemented.
- No "Requirements" heading, no mention of requirements, and nothing about what tests check or rely on.
- Plain markdown. Add no more words than the facts need.
