"""Build the 'Kaggle Task Texts' artifact page (2026-11-02): every public Kaggle task's problem statement exactly as the
agent reads it, how much each PR body says beyond its title, and the same measure for our train texts.

usage: .venv/bin/python -I analysis/kaggle_texts_page.py --train-words <train_words.json> --out results/task_map/kaggle_texts.html

Inputs: data/tasks.jsonl (the 129 public tasks), tasks/manifest.csv (split), runs/judge/triage_v2_cal (category,
difficulty), results/train_triage/code_size.tsv (code tokens). Body words = training/judge/test_v3_select.body_words
with the title taken as the first line (identical to the blank-line split for all 129 Kaggle texts; train issue texts
put the body on the next line). --train-words holds the train-side bin counts computed the same way.
Verified 2026-11-02 against the GitHub API: all 129 problem statements equal PR title + blank line + PR body.
"""
import argparse
import collections
import csv
import glob
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training/judge"))
from test_v3_select import body_words  # noqa: E402

BINS = ["0", "1-10", "11-30", "31-120", ">120"]


def bw(t):
    t = t.replace("\r\n", "\n").lstrip("\n")
    first, _, rest = t.partition("\n")
    return body_words(first + "\n\n" + rest.lstrip("\n"))


def wbin(w):
    return "0" if w == 0 else "1-10" if w <= 10 else "11-30" if w <= 30 else "31-120" if w <= 120 else ">120"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-words", required=True)
    ap.add_argument("--out", default=str(ROOT / "results/task_map/kaggle_texts.html"))
    a = ap.parse_args()
    man = {r["id"]: r for r in csv.DictReader(open(ROOT / "tasks/manifest.csv"))}
    lab = {}
    for f in glob.glob(str(ROOT / "runs/judge/triage_v2_cal/*.json")):
        if not f.endswith("run.json"):
            o = json.load(open(f))
            lab[o["id"]] = o.get("label") or {}
    cz = {r["id"]: int(r["tok_code"]) for r in csv.DictReader(open(ROOT / "results/train_triage/code_size.tsv"), delimiter="\t")}
    tasks = []
    for l in open(ROOT / "data/tasks.jsonl"):
        r = json.loads(l)
        i, ps = r["instance_id"], r["problem_statement"]
        w = bw(ps)
        tasks.append({"id": i, "repo": r["repo"], "num": i.rsplit("_", 1)[1], "split": man[i]["split"],
                      "created": r["created_at"][:10], "words": w, "bin": wbin(w), "chars": len(ps),
                      "refs": len(re.findall(r"#\d+|/issues/\d+|/pull/\d+|/discussions/\d+", ps)),
                      "template": "<!--" in ps, "category": lab.get(i, {}).get("category", ""),
                      "difficulty": lab.get(i, {}).get("difficulty", ""), "code_tok": cz.get(i), "text": ps})
    tw = json.load(open(a.train_words))
    n = len(tasks)
    kc = collections.Counter(t["bin"] for t in tasks)
    stats = {
        "n": n,
        "median": sorted(t["words"] for t in tasks)[n // 2],
        "le10": sum(t["words"] <= 10 for t in tasks), "zero": kc["0"], "le30": sum(t["words"] <= 30 for t in tasks),
        "refs": sum(t["refs"] > 0 for t in tasks), "template": sum(t["template"] for t in tasks),
        "hints_empty": n,
        "kaggle_bins": {b: kc[b] for b in BINS},
        "train_bins": tw["train"], "train_n": tw["train_n"], "train_median": tw["train_median"],
        "rl_bins": tw["rl"], "rl_n": tw["rl_n"], "rl_median": tw["rl_median"],
        "repos": {rp: {"n": len(g), "median": sorted(g)[len(g) // 2], "le10": sum(x <= 10 for x in g)}
                  for rp in sorted({t["repo"] for t in tasks})
                  for g in [[t["words"] for t in tasks if t["repo"] == rp]]},
    }
    data = json.dumps({"tasks": tasks, "stats": stats}).replace("</", "<\\/")
    html = TEMPLATE.replace("__DATA__", data)
    Path(a.out).write_text(html)
    print(f"wrote {a.out} ({len(html) // 1024} KB, {n} tasks)")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Kaggle Task Texts</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans+Condensed:wght@500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<style>
/* Layout: summary band (facts, word-count chart, by-repo) above a filterable list of all 129 task texts, shortest first. */
:root {
  --bg: #f3f4f1; --surface: #ffffff; --ink: #1d2328; --muted: #5d6870; --line: #d9ddd6;
  --accent: #1f6f78; --accent-soft: #dcecec; --warn: #9a5b00; --warn-soft: #f6ead3;
  --b0: #b8462e; --b1: #d58a3c; --b2: #c9b35a; --b3: #7aa39a; --b4: #3f7f8a;
  --font-display: "IBM Plex Sans Condensed", "Arial Narrow", sans-serif;
  --font-body: "IBM Plex Sans", system-ui, sans-serif;
  --font-mono: "IBM Plex Mono", ui-monospace, Menlo, monospace;
  color-scheme: light;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #15191c; --surface: #1d2327; --ink: #e5e8e6; --muted: #9aa5ac; --line: #303a40;
  --accent: #6fb8bf; --accent-soft: #1f3538; --warn: #e3a54a; --warn-soft: #3a2f1c;
  --b0: #e07a62; --b1: #e3a463; --b2: #d6c37a; --b3: #8fbcb2; --b4: #6aa9b3; color-scheme: dark; } }
:root[data-theme="dark"] {
  --bg: #15191c; --surface: #1d2327; --ink: #e5e8e6; --muted: #9aa5ac; --line: #303a40;
  --accent: #6fb8bf; --accent-soft: #1f3538; --warn: #e3a54a; --warn-soft: #3a2f1c;
  --b0: #e07a62; --b1: #e3a463; --b2: #d6c37a; --b3: #8fbcb2; --b4: #6aa9b3; color-scheme: dark; }
* { box-sizing: border-box; }
html, body { margin: 0; background: var(--bg); color: var(--ink); font: 15px/1.5 var(--font-body); }
main { max-width: 1100px; margin: 0 auto; padding: 28px 18px 60px; display: grid; gap: 22px; }
h1, h2 { font-family: var(--font-display); text-wrap: balance; margin: 0; letter-spacing: .01em; }
h1 { font-size: 30px; font-weight: 600; }
h2 { font-size: 19px; font-weight: 600; }
.lede { color: var(--muted); max-width: 70ch; margin: 6px 0 0; }
.facts { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px; }
.fact { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; display: grid; gap: 4px; }
.fact b { font: 600 24px/1.1 var(--font-display); font-variant-numeric: tabular-nums; }
.fact span { color: var(--muted); font-size: 13.5px; }
.panel { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 16px 18px; display: grid; gap: 12px; }
.note { background: var(--warn-soft); border-left: 4px solid var(--warn); border-radius: 6px; padding: 10px 14px; max-width: 80ch; }
.chart { display: grid; gap: 10px; }
.crow { display: grid; grid-template-columns: 150px 1fr; gap: 10px; align-items: center; }
.crow .who { font-size: 13.5px; color: var(--muted); }
.crow .who b { color: var(--ink); font-weight: 600; }
.stack { display: flex; height: 26px; border-radius: 5px; overflow: hidden; border: 1px solid var(--line); }
.stack div { display: flex; align-items: center; justify-content: center; font: 500 12px var(--font-mono); color: #fff; min-width: 0; white-space: nowrap; overflow: hidden; }
.legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 13px; color: var(--muted); }
.legend i { display: inline-block; width: 11px; height: 11px; border-radius: 2px; margin-right: 5px; vertical-align: -1px; }
table.repo { border-collapse: collapse; font-variant-numeric: tabular-nums; font-size: 14px; }
table.repo th, table.repo td { text-align: left; padding: 5px 14px 5px 0; border-bottom: 1px solid var(--line); }
table.repo th { color: var(--muted); font-weight: 500; }
ul.checks { margin: 0; padding-left: 20px; display: grid; gap: 6px; max-width: 85ch; }
.controls { display: flex; flex-wrap: wrap; gap: 8px 18px; align-items: center; }
.group { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.group > span { font-size: 13px; color: var(--muted); margin-right: 2px; }
button.chip { font: 500 13px var(--font-body); border: 1px solid var(--line); background: var(--surface); color: var(--ink); border-radius: 999px; padding: 3px 11px; cursor: pointer; }
button.chip[aria-pressed="true"] { background: var(--accent); border-color: var(--accent); color: #fff; }
button.chip:focus-visible, input:focus-visible, a:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
input#q { font: 14px var(--font-body); padding: 5px 10px; border: 1px solid var(--line); border-radius: 6px; background: var(--surface); color: var(--ink); min-width: 220px; }
#count { font-size: 13.5px; color: var(--muted); font-variant-numeric: tabular-nums; }
.list { display: grid; gap: 10px; }
.card { background: var(--surface); border: 1px solid var(--line); border-left: 5px solid var(--line); border-radius: 7px; padding: 10px 14px; display: grid; gap: 8px; }
.meta { display: flex; flex-wrap: wrap; gap: 6px 14px; align-items: baseline; font-size: 13px; color: var(--muted); font-variant-numeric: tabular-nums; }
.meta a { font: 600 14px var(--font-mono); color: var(--accent); text-decoration: none; }
.meta a:hover { text-decoration: underline; }
.pill { font: 500 12px var(--font-mono); padding: 1px 8px; border-radius: 999px; color: #fff; }
.tag { font-size: 12px; border: 1px solid var(--line); border-radius: 4px; padding: 0 6px; }
pre.text { margin: 0; font: 13px/1.5 var(--font-mono); white-space: pre-wrap; overflow-wrap: anywhere; max-height: 16em; overflow: auto; background: var(--bg); border-radius: 5px; padding: 8px 10px; }
@media (max-width: 520px) { .crow { grid-template-columns: 1fr; } h1 { font-size: 25px; } }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
</style>
</head>
<body>
<main>
<header>
  <h1>What the agent reads on Kaggle: all 129 public tasks</h1>
  <p class="lede">Every public task's problem statement exactly as the harness sends it, how much its PR body says beyond the title, and the same measure for our training texts. Checked 2 Nov 2026.</p>
</header>
<section class="facts" id="facts"></section>
<section class="note" id="correction"></section>
<section class="panel">
  <h2>Words the body adds beyond the title</h2>
  <div class="chart" id="chart"></div>
  <div class="legend" id="legend"></div>
  <p class="lede" style="margin:0">Counted after removing HTML comments, template checklists, headings, links and bare issue references. Our training texts are the GitHub issue (the bug report), with any approved "Requirements:" note left out.</p>
</section>
<section class="panel">
  <h2>By repository</h2>
  <div style="overflow-x:auto"><table class="repo" id="repos"></table></div>
</section>
<section class="panel">
  <h2>Checked, so nothing is missed</h2>
  <ul class="checks" id="checks"></ul>
</section>
<section class="panel">
  <h2>Every task text</h2>
  <div class="controls">
    <div class="group" id="f-repo"><span>Repo</span></div>
    <div class="group" id="f-bin"><span>Body words</span></div>
    <div class="group" id="f-split"><span>Split</span></div>
    <input id="q" type="search" placeholder="Search text or id" aria-label="Search task text or id">
    <span id="count"></span>
  </div>
  <div class="list" id="list"></div>
</section>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('data').textContent);
const S = D.stats, T = D.tasks;
const BINS = ['0','1-10','11-30','31-120','>120'];
const BIN_LABEL = {'0':'none','1-10':'1–10','11-30':'11–30','31-120':'31–120','>120':'over 120'};
const BIN_VAR = {'0':'--b0','1-10':'--b1','11-30':'--b2','31-120':'--b3','>120':'--b4'};
const pct = (a, b) => Math.round(100 * a / b) + '%';
const el = (tag, attrs = {}, kids = []) => { const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) { if (k === 'text') e.textContent = v; else if (k === 'style') e.style.cssText = v; else e.setAttribute(k, v); }
  for (const k of kids) e.append(k); return e; };

const facts = [
  [`${S.n} of ${S.n}`, 'problem statements equal the PR title, a blank line and the PR body, checked against GitHub'],
  [`${S.median} words`, `median beyond the title; our training texts: ${S.train_median}`],
  [`${pct(S.le10, S.n)} (${S.le10})`, `say 10 words or fewer beyond the title; ${S.zero} say nothing at all. Training: ${pct(S.train_bins['0'] + S.train_bins['1-10'], S.train_n)}`],
  [`${S.refs} of ${S.n}`, 'point to an issue, PR or discussion the agent cannot open (it runs offline)'],
];
for (const [b, s] of facts) document.getElementById('facts').append(el('div', {class: 'fact'}, [el('b', {text: b}), el('span', {text: s})]));

document.getElementById('correction').append(
  el('b', {text: 'Correction to what I told you. '}),
  document.createTextNode(`I said 39% of Kaggle tasks are a title plus a line. That came from the triage label. Counted word by word, ${pct(S.le10, S.n)} add 10 words or fewer and ${pct(S.zero, S.n)} add nothing; ${pct(S.n - S.le30, S.n)} add more than 30 words. Terse texts are mostly rich (median ${S.repos['Textualize/rich'].median} words); fastapi PRs are wordier (median ${S.repos['fastapi/fastapi'].median}).`));

const chart = document.getElementById('chart');
for (const [who, bins, n, med] of [['Kaggle public', S.kaggle_bins, S.n, S.median], ['Our train pool', S.train_bins, S.train_n, S.train_median], ['Our RL pool', S.rl_bins, S.rl_n, S.rl_median]]) {
  const stack = el('div', {class: 'stack', role: 'img', 'aria-label': `${who}: ` + BINS.map(b => `${BIN_LABEL[b]} ${pct(bins[b], n)}`).join(', ')});
  for (const b of BINS) { const w = 100 * bins[b] / n; const seg = el('div', {style: `width:${w}%;background:var(${BIN_VAR[b]})`, title: `${BIN_LABEL[b]}: ${bins[b]} of ${n}`});
    if (w >= 6) seg.textContent = Math.round(w) + '%'; stack.append(seg); }
  chart.append(el('div', {class: 'crow'}, [el('div', {class: 'who'}, [el('b', {text: who}), document.createTextNode(` · ${n} tasks · median ${med}`)]), stack]));
}
const legend = document.getElementById('legend');
for (const b of BINS) legend.append(el('span', {}, [el('i', {style: `background:var(${BIN_VAR[b]})`}), document.createTextNode(BIN_LABEL[b] + (b === '0' ? ' (title only)' : ' words'))]));

const rt = document.getElementById('repos');
rt.append(el('tr', {}, ['repo', 'tasks', 'median body words', '10 words or fewer'].map(h => el('th', {text: h}))));
for (const [rp, r] of Object.entries(S.repos).sort((a, b) => b[1].n - a[1].n))
  rt.append(el('tr', {}, [el('td', {text: rp}), el('td', {text: r.n}), el('td', {text: r.median}), el('td', {text: `${r.le10} (${pct(r.le10, r.n)})`})]));

const checks = [
  `What the harness sends (competition harness guide, section 5.2): the repo name, the problem statement, hints (only when present), the budget, the sandbox rules, the tool list and a file listing of the workspace. Nothing else about the task.`,
  `Hints are empty for all ${S.n} public tasks, so the problem statement is the only task text.`,
  `The problem statement is built from the PR, not the issue: ${S.n} of ${S.n} match PR title + blank line + body exactly. The bug report a PR fixes is not included, even when the body only says "Fixes #123".`,
  `${S.template} texts still contain the PR template's HTML comments; the agent sees those too.`,
  `The hidden test set is not public. If it follows the public repo mix, rich's terse PRs make up a large share.`,
];
for (const c of checks) document.getElementById('checks').append(el('li', {text: c}));

const state = {repo: 'all', bin: 'all', split: 'all', q: ''};
function chips(id, key, values, label) {
  const g = document.getElementById(id);
  for (const v of ['all', ...values]) {
    const b = el('button', {class: 'chip', type: 'button', 'aria-pressed': String(state[key] === v), id: `chip-${key}-${v.replace(/[^a-z0-9]/gi, '')}`, text: v === 'all' ? 'all' : (label ? label(v) : v)});
    b.addEventListener('click', () => { state[key] = v; for (const x of g.querySelectorAll('button')) x.setAttribute('aria-pressed', String(x === b)); render(); });
    g.append(b);
  }
}
chips('f-repo', 'repo', [...new Set(T.map(t => t.repo))].sort(), v => v.split('/')[1]);
chips('f-bin', 'bin', BINS, v => BIN_LABEL[v]);
chips('f-split', 'split', [...new Set(T.map(t => t.split))].sort());
document.getElementById('q').addEventListener('input', e => { state.q = e.target.value.toLowerCase(); render(); });

const sorted = [...T].sort((a, b) => a.words - b.words || a.chars - b.chars);
function card(t) {
  const meta = el('div', {class: 'meta'}, [
    el('a', {href: `https://github.com/${t.repo}/pull/${t.num}`, text: t.id}),
    el('span', {class: 'pill', style: `background:var(${BIN_VAR[t.bin]})`, text: `${t.words} words`}),
    el('span', {text: t.repo}), el('span', {class: 'tag', text: t.split}),
    el('span', {text: t.category ? `${t.category.replace('_', ' ')} · difficulty ${t.difficulty}` : ''}),
    el('span', {text: t.code_tok != null ? `fix ${t.code_tok} code tokens` : ''}),
    el('span', {text: t.created}),
  ]);
  return el('article', {class: 'card', style: `border-left-color:var(${BIN_VAR[t.bin]})`}, [meta, el('pre', {class: 'text', text: t.text})]);
}
function render() {
  const list = document.getElementById('list'); list.replaceChildren();
  let n = 0;
  for (const t of sorted) {
    if (state.repo !== 'all' && t.repo !== state.repo) continue;
    if (state.bin !== 'all' && t.bin !== state.bin) continue;
    if (state.split !== 'all' && t.split !== state.split) continue;
    if (state.q && !(t.text.toLowerCase().includes(state.q) || t.id.toLowerCase().includes(state.q))) continue;
    list.append(card(t)); n++;
  }
  document.getElementById('count').textContent = `${n} of ${T.length} tasks, fewest words first`;
}
render();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
