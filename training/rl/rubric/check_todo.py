"""Check to-do lists written by the model against the rules of todo_prompt.md that code can verify.

usage: python3 training/rl/rubric/check_todo.py <requests.jsonl> <answers.jsonl> [--show]
  requests.jsonl = todo_requests.py output; answers.jsonl = one row per task {id, text} with the model's raw reply.
  Prints one line per task (ok or its problems) and the totals; --show also prints each list.

Checked here (form only):
  json      the reply is one JSON object with summary, place, lines
  lines     every line has quote, tests, must, a known kind and tag; 1 to 8 `add` lines (the prompt aims for 5)
  quote     1 to 4 quoted lines, each found in a line of the hidden test changes (spacing ignored)
  tests     every named test is a required test (parameter brackets ignored)
  place     1 to 3 places, and each file is a source file the reference fix changes
  keep      a `keep` line gives the old code (`old_code` is not empty)
Whether a list is RIGHT (enough, needed, open) is checked later with the reference fix and the solved tries.
"""
import json
import re
import sys

KINDS, TAGS = {"add", "keep", "unclear"}, {"behaviour", "interface"}


def parse(text: str) -> dict:
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.S)
    return json.loads(m.group(1) if m else text[text.index("{"): text.rindex("}") + 1])


def norm(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip()


def bare(test: str) -> str:
    """A test's function name: no file, no class, no parameter brackets."""
    return test.split("[")[0].split("::")[-1].split(".")[-1].strip()


def problems(req: dict, text: str) -> tuple[list[str], dict | None]:
    try:
        a = parse(text)
    except Exception as e:
        return [f"json: {type(e).__name__}"], None
    out = []
    lines, place = a.get("lines") or [], a.get("place") or []
    if not a.get("summary"):
        out.append("json: no summary")
    test_text = "\n".join(norm(x[1:]) for x in req["test_patch"].splitlines() if x[:1] in "+- ")
    required = {bare(t) for t in req["required_tests"]}
    n_add = 0
    for ln in lines:
        lid = ln.get("id", "?")
        if ln.get("kind") not in KINDS or ln.get("tag") not in TAGS or not ln.get("must"):
            out.append(f"lines: {lid} has a bad kind, tag or empty must")
        n_add += ln.get("kind") == "add"
        quoted = [norm(q) for q in str(ln.get("quote") or "").splitlines() if norm(q)]
        missing = [q for q in quoted if q not in test_text]
        if not 1 <= len(quoted) <= 4 or missing:
            out.append(f"quote: {lid} " + (f"not in the tests: {missing[0][:60]!r}" if missing
                                           else f"has {len(quoted)} lines"))
        named = ln.get("tests") or []
        wrong = [t for t in named if bare(str(t)) not in required]
        if not named or wrong:
            out.append(f"tests: {lid} " + (f"names {str(wrong[0])[:60]!r}" if wrong else "names none"))
        if ln.get("kind") == "keep" and not str(ln.get("old_code") or "").strip():
            out.append(f"keep: {lid} does not give the old code")
    if not 1 <= n_add <= 8:
        out.append(f"lines: {n_add} add lines")
    if not 1 <= len(place) <= 3:
        out.append(f"place: {len(place)} places")
    for p in place:
        if p.get("file") not in req["gold_files"]:
            out.append(f"place: {p.get('file')} is not a source file of the reference fix")
    return out, a


def main() -> None:
    reqs = {r["id"]: r for r in map(json.loads, open(sys.argv[1]))}
    show = "--show" in sys.argv
    n = bad = 0
    kinds = {"add": 0, "keep": 0, "unclear": 0}
    for row in map(json.loads, open(sys.argv[2])):
        probs, a = problems(reqs[row["id"]], row["text"])
        n += 1
        bad += bool(probs)
        for ln in (a or {}).get("lines") or []:
            kinds[ln.get("kind")] = kinds.get(ln.get("kind"), 0) + 1
        print(f"{row['id']}: " + ("ok" if not probs else "; ".join(probs)))
        if show and a:
            for ln in a.get("lines") or []:
                print(f"    {ln.get('id')} [{ln.get('kind')}, {ln.get('tag')}] {ln.get('must')}")
    print(f"{n} lists, {bad} with problems, lines by kind {kinds}")


if __name__ == "__main__":
    main()
