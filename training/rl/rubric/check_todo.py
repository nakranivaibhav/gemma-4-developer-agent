"""Check to-do lists written by the model against the rules of todo_prompt.md that code can verify.

usage: python3 training/rl/rubric/check_todo.py <requests.jsonl> <answers.jsonl> [--show]
  requests.jsonl = todo_requests.py output; answers.jsonl = one row per task {id, text} with the model's raw reply.
  Prints one line per task (ok or its problems) and the totals; --show also prints each list.

Checked here (form only):
  json      the reply is one JSON object with summary, place, lines
  lines     every line has quote, test, must, a known kind and tag; 1 to 5 `add` lines
  quote     every quoted line is in the hidden test changes (leading +/- and spaces ignored)
  test      the named test is one of the required tests
  place     at least one place, and each file is a source file the reference fix changes
  keep      a `keep` line shows the old code (`before` is not "not shown")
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
    return re.sub(r"\s+", " ", line.strip().lstrip("+-").strip())


def problems(req: dict, text: str) -> tuple[list[str], dict | None]:
    try:
        a = parse(text)
    except Exception as e:
        return [f"json: {type(e).__name__}"], None
    out = []
    lines, place = a.get("lines") or [], a.get("place") or []
    if not a.get("summary"):
        out.append("json: no summary")
    test_lines = {norm(x) for x in req["test_patch"].splitlines()} - {""}
    short = {t.split("::")[-1].split("[")[0] for t in req["required_tests"]}
    n_add = 0
    for ln in lines:
        lid = ln.get("id", "?")
        if ln.get("kind") not in KINDS or ln.get("tag") not in TAGS or not ln.get("must"):
            out.append(f"lines: {lid} has a bad kind, tag or empty must")
        n_add += ln.get("kind") == "add"
        quoted = [norm(q) for q in str(ln.get("quote") or "").splitlines() if norm(q)]
        missing = [q for q in quoted if q not in test_lines]
        if not quoted or missing:
            out.append(f"quote: {lid} " + (f"not in the tests: {missing[0][:60]!r}" if missing else "is empty"))
        named = str(ln.get("test") or "")
        if named not in req["required_tests"] and named.split("::")[-1].split("[")[0] not in short:
            out.append(f"test: {lid} names {named[:60]!r}")
        if ln.get("kind") == "keep" and "not shown" in str(ln.get("before") or "not shown").lower():
            out.append(f"keep: {lid} does not show the old code")
    if not 1 <= n_add <= 5:
        out.append(f"lines: {n_add} add lines")
    if not place:
        out.append("place: none")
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
