"""Scores, comparisons and the viewer of the image benchmark.

Works on plain result rows, one per (model, condition, row id), as vision.py score builds them.
It reads no release and asks no model. Every file is written into the folder it is given.
"""

import csv
import html
import json
import math
import random
from collections import Counter, defaultdict
from itertools import combinations

from bench import atomic, atomic_text

CONDITIONS = ("full", "no_image", "shuffled")
TAGS = ("split", "track", "task_type", "domain", "eval_kind", "answer_type", "has_image", "needs_image",
        "image_kinds")
FIELDS = ("model", "condition", "id", "split", "split_group", "track", "task_type", "domain", "eval_kind",
          "answer_type", "has_image", "needs_image", "image_kinds", "status", "auto", "key_points", "must_not",
          "verdict", "basis", "judged_by", "detail")
SEED = 1
SAMPLES = 2000


def graded(row):
    """Whether a result row has a verdict of pass or fail. Returns bool."""
    return row["verdict"] in ("pass", "fail")


def average(values):
    """The mean of some numbers, as a float. Returns a float."""
    values = list(values)
    return math.fsum(values) / len(values)


def rate(rows):
    """Pass rate over the graded rows, by row and by split group (mean of the group means).

    Returns {"rows", "passed", "row_rate", "groups", "group_rate", "auto_only", "not_graded", "missing"};
    the rates are None when nothing was graded.
    """
    groups = defaultdict(list)
    for row in rows:
        if graded(row):
            groups[row["split_group"]].append(row["verdict"] == "pass")
    count = sum(map(len, groups.values()))
    passed = sum(map(sum, groups.values()))
    return {
        "rows": count, "passed": passed, "row_rate": passed / count if count else None,
        "groups": len(groups), "group_rate": average(average(g) for g in groups.values()) if groups else None,
        "auto_only": sum(graded(r) and r["basis"] == "auto only" for r in rows),
        "not_graded": sum(r["verdict"].startswith("not graded") for r in rows),
        "missing": sum(r["verdict"] == "missing" for r in rows),
    }


def breakdown(rows):
    """Pass rates overall and for each value of each tag. Returns {"overall": rate, "by": {tag: {value: rate}}}."""
    by = {}
    for tag in TAGS:
        values = defaultdict(list)
        for row in rows:
            values[str(row[tag])].append(row)
        by[tag] = {value: rate(values[value]) for value in sorted(values)}
    return {"overall": rate(rows), "by": by}


def mcnemar(first, second):
    """Exact two-sided McNemar test on the two counts of discordant pairs. Returns the p-value."""
    total = first + second
    if not total:
        return 1.0
    tail = sum(math.comb(total, k) for k in range(min(first, second) + 1))
    return min(1.0, 2 * tail / 2 ** total)


def bootstrap(values, seed=SEED, samples=SAMPLES):
    """95% percentile interval of the mean of one value per split group, resampling whole groups.

    Returns {"low", "high", "groups", "samples", "seed"}; low and high are None without groups.
    """
    result = {"low": None, "high": None, "groups": len(values), "samples": samples, "seed": seed}
    if values:
        rng = random.Random(seed)
        means = sorted(average(rng.choices(values, k=len(values))) for _ in range(samples))
        result.update(low=means[int(0.025 * samples)], high=means[math.ceil(0.975 * samples) - 1])
    return result


def difference(first, second):
    """Second minus first on rows that both graded, by row and by split group.

    `first` and `second` map a row id to its result row.
    Returns {"rows", "groups", "first", "second", "row_difference", "group_difference", "per_group"}.
    """
    ids = sorted(i for i in first if i in second and graded(first[i]) and graded(second[i]))
    groups = defaultdict(list)
    for i in ids:
        groups[first[i]["split_group"]].append((second[i]["verdict"] == "pass") - (first[i]["verdict"] == "pass"))
    per_group = [average(groups[g]) for g in sorted(groups)]
    one, two = rate([first[i] for i in ids]), rate([second[i] for i in ids])
    return {"rows": len(ids), "groups": len(groups), "first": one["row_rate"], "second": two["row_rate"],
            "row_difference": two["row_rate"] - one["row_rate"] if ids else None,
            "group_difference": average(per_group) if ids else None, "per_group": per_group, "ids": ids}


def paired(first, second, seed=SEED):
    """Compare two models on the rows both answered, under one condition.

    Returns counts of both, only_first, only_second, neither, the exact McNemar p-value, the difference
    in pass rate (second minus first) by row and by group, and a bootstrap interval over split groups.
    """
    gap = difference(first, second)
    cells = Counter((first[i]["verdict"] == "pass", second[i]["verdict"] == "pass") for i in gap.pop("ids"))
    only_first, only_second = cells[True, False], cells[False, True]
    return {"rows": gap["rows"], "groups": gap["groups"], "both": cells[True, True], "only_first": only_first,
            "only_second": only_second, "neither": cells[False, False],
            "mcnemar_p": mcnemar(only_first, only_second), "first": gap["first"], "second": gap["second"],
            "row_difference": gap["row_difference"], "group_difference": gap["group_difference"],
            "bootstrap": bootstrap(gap["per_group"], seed)}


def visual(rows):
    """Whether one model used the pictures, on rows with images and on those marked needs_image.

    visual_gain is pass(full) - pass(no_image); grounding is pass(full) - pass(shuffled); each on the
    rows graded under both conditions. Returns {"images": {...}, "needs_image": {...}}.
    """
    result = {}
    for scope, tag in (("images", "has_image"), ("needs_image", "needs_image")):
        by = {c: {r["id"]: r for r in rows if r["condition"] == c and r[tag] == "yes"} for c in CONDITIONS}
        result[scope] = {}
        for name, other in (("visual_gain", "no_image"), ("grounding", "shuffled")):
            gap = difference(by[other], by["full"])
            result[scope][name] = {"rows": gap["rows"], "groups": gap["groups"], "full": gap["second"],
                                   other: gap["first"], "row_difference": gap["row_difference"],
                                   "group_difference": gap["group_difference"]}
    return result


def summarize(results, info, seed=SEED):
    """The JSON summary of a scored split.

    `results` holds one row per (model, condition, row id); `info` is copied in first (manifest pin,
    split, models, dry_run). Returns a dict with status counts, rates, visual and paired comparisons.
    """
    models = list(dict.fromkeys(r["model"] for r in results))
    summary = dict(info, statuses={}, rates={}, visual={}, paired={})
    for model in models:
        mine = [r for r in results if r["model"] == model]
        summary["statuses"][model] = dict(sorted(Counter(r["status"] for r in mine).items()))
        summary["rates"][model] = {c: breakdown([r for r in mine if r["condition"] == c]) for c in CONDITIONS
                                   if any(r["condition"] == c for r in mine)}
        summary["visual"][model] = visual(mine)
    for first, second in combinations(models, 2):
        summary["paired"][f"{first} vs {second}"] = {
            c: paired({r["id"]: r for r in results if r["model"] == first and r["condition"] == c},
                      {r["id"]: r for r in results if r["model"] == second and r["condition"] == c}, seed)
            for c in CONDITIONS}
    summary["complete"] = not any(r["verdict"] == "missing" for r in results)
    return summary


def percent(value):
    """A rate as text for the page. Returns text."""
    return "–" if value is None else f"{100 * value:.1f}%"


def signed(value):
    """A difference in percentage points, with its sign, as text for the page. Returns text."""
    return "–" if value is None else f"{100 * value:+.1f}"


def table(head, rows):
    """An HTML table; every cell is escaped. Returns text."""
    cells = "".join("<th>" + html.escape(str(h)) + "</th>" for h in head)
    body = "".join("<tr>" + "".join("<td>" + html.escape(str(v)) + "</td>" for v in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{cells}</tr></thead><tbody>{body}</tbody></table></div>'


PAGE = """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Image benchmark results</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:36px 20px 100px;max-width:1130px;background:#f5f7f8;color:#122c3b;font:16px/1.55 system-ui}
p{max-width:890px}h1{font-size:30px;line-height:1.25;margin:8px 0}h2{font-size:21px;margin:32px 0 10px}h3{font-size:16px;margin:14px 0 4px}
small{color:#496575;letter-spacing:.05em}.scroll,article{border:1px solid #d2dce0;background:white;border-radius:12px;margin:12px 0;overflow:auto}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
td,th{padding:10px 12px;text-align:right;white-space:nowrap;border-bottom:1px solid #e5ecec}
td:first-child,th:first-child{text-align:left;font-weight:600}th{background:#e3eeef;color:#20454b}
article{padding:16px}pre{font:14px/1.6 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere;margin:6px 0}
select{padding:9px;margin:6px 10px 6px 0;border:1px solid #859bab;border-radius:8px;background:white;color:inherit;font-size:15px;max-width:100%}
img{max-width:100%;height:auto;border:1px solid #d2dce0;border-radius:8px;margin:6px 6px 6px 0}img.sent{max-height:160px}
.yes{color:#007153}.no{color:#93380a}.dry{background:#fff1c2;border:2px solid #b97a00;border-radius:12px;padding:12px 16px;font-weight:600}
li{margin:.3em 0}
</style><body><small>PRIVATE EVALUATION &nbsp; / &nbsp; IMAGE BENCHMARK</small>
"""
VIEWER = """<h2>Inspect the answers</h2>
<label for="case">Row </label><select id="case"></select>
<label for="model">Model </label><select id="model"><option value="">All models</option></select>
<label for="condition">Condition </label><select id="condition"><option value="">All conditions</option></select>
<article id="question"></article><div id="out"></div><script>
const cases=CASESHERE,pictures=PICTURESHERE;
const pick=id=>document.querySelector('#'+id),one=pick('case'),model=pick('model'),condition=pick('condition');
for(const c of cases)one.add(new Option(c.id+' · '+c.answer_type+(c.images.length?' · '+c.images.length+' image(s)':''),c.id));
for(const m of new Set(cases.flatMap(c=>c.answers.map(a=>a.model))))model.add(new Option(m,m));
for(const m of new Set(cases.flatMap(c=>c.answers.map(a=>a.condition))))condition.add(new Option(m,m));
function add(el,tag,text,css){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(css)n.className=css;el.append(n);return n}
function show(el,paths,css){for(const p of paths){const i=add(el,'img','',css);i.src=pictures[p];i.alt='picture of the question'}}
function list(el,title,items){if(!items.length)return;add(el,'h3',title);const ol=add(el,'ol');for(const s of items)add(ol,'li',s)}
function render(){
 const c=cases.find(c=>c.id===one.value),q=pick('question'),out=pick('out');q.replaceChildren();out.replaceChildren();
 if(!c)return;
 add(q,'h3','Question');if(c.system)add(q,'pre','[system] '+c.system);show(q,c.images);add(q,'pre',c.question);
 add(q,'h3','Reference answer');add(q,'pre',c.reference);
 list(q,'Key points',c.key_points);list(q,'Forbidden claims',c.must_not);list(q,'Only the picture shows',c.image_facts);
 for(const a of c.answers.filter(a=>(!model.value||a.model===model.value)&&(!condition.value||a.condition===condition.value))){
  const el=add(out,'article');
  add(el,'strong',a.model+' · '+a.condition+' · '+a.status+' · '+a.verdict+(a.basis?' ('+a.basis+')':''),a.verdict==='pass'?'yes':'no');
  add(el,'p','automatic: '+a.auto+' · key points: '+a.key_points+' · forbidden claims: '+a.must_not+(a.judged_by?' · judged by '+a.judged_by:''));
  if(a.condition==='shuffled'){add(el,'p','Pictures sent instead of the row\\'s own:');show(el,a.images,'sent')}
  add(el,'pre',a.answer||'No answer.');
  if(a.detail)add(el,'p',a.detail);
 }}
one.onchange=model.onchange=condition.onchange=render;render();
</script></body></html>"""


def page(summary, cases, pictures):
    """One self-contained HTML page: tables, then every question with its pictures, reference and answers.

    Pictures are data URLs, so the page refers to no other file. Returns the page as text.
    """
    dry = summary.get("dry_run")
    parts = [PAGE]
    if dry:
        parts.append('<p class="dry">DRY RUN. No model was asked. The answers come from the built-in echo clients, '
                     "so these numbers show the format of the report and say nothing about any model.</p>")
    parts.append("<h1>" + ("Dry run of the image benchmark" if dry else "Image benchmark") + "</h1><p>Split <b>"
                 + html.escape(str(summary["split"])) + "</b> of release <b>"
                 + html.escape(str(summary["manifest"])[:16])
                 + "</b>. One answer per model, condition and row. A row passes when its automatic check passes, "
                 "enough key points hold and no forbidden claim is made. The group rate gives every split group "
                 "equal weight.</p>")
    if not summary["complete"]:
        parts.append("<p><b>Incomplete.</b> Some answers are missing; the rates cover the graded rows only.</p>")
    parts.append("<h2>Pass rates</h2>" + table(
        ["Model", "Condition", "Graded rows", "Passed", "Row rate", "Groups", "Group rate", "Auto only",
         "Not graded", "Missing"],
        [[model, condition, r["rows"], r["passed"], percent(r["row_rate"]), r["groups"], percent(r["group_rate"]),
          r["auto_only"], r["not_graded"], r["missing"]]
         for model, conditions in summary["rates"].items() for condition, b in conditions.items()
         for r in [b["overall"]]]))
    parts.append("<h2>Did the model use the picture</h2><p>Visual gain is the pass rate with the row's own pictures "
                 "minus the pass rate without any picture. Grounding is the pass rate with the row's own pictures "
                 "minus the pass rate with pictures of another row. Both are in percentage points, on rows graded "
                 "under both conditions.</p>" + table(
        ["Model", "Rows", "Measure", "Paired rows", "Full", "Control", "Difference by row", "By group"],
        [[model, scope.replace("_", " "), name.replace("_", " "), g["rows"], percent(g["full"]),
          percent(g[other]), signed(g["row_difference"]), signed(g["group_difference"])]
         for model, scopes in summary["visual"].items() for scope, measures in scopes.items()
         for name, other in (("visual_gain", "no_image"), ("grounding", "shuffled")) for g in [measures[name]]]))
    if summary["paired"]:
        parts.append("<h2>Model against model</h2><p>Second minus first on the rows both answered. The p-value is "
                     "the exact McNemar test. The interval is a 95% bootstrap over split groups.</p>" + table(
            ["Pair", "Condition", "Rows", "Both", "Only first", "Only second", "Neither", "p", "Difference by row",
             "By group", "95% interval", "Groups"],
            [[pair, condition, p["rows"], p["both"], p["only_first"], p["only_second"], p["neither"],
              f"{p['mcnemar_p']:.4f}", signed(p["row_difference"]), signed(p["group_difference"]),
              signed(p["bootstrap"]["low"]) + " to " + signed(p["bootstrap"]["high"]), p["groups"]]
             for pair, conditions in summary["paired"].items() for condition, p in conditions.items()]))
    for tag in TAGS[1:]:
        rows = [[model, condition, value, r["rows"], r["passed"], percent(r["row_rate"]), r["groups"],
                 percent(r["group_rate"])]
                for model, conditions in summary["rates"].items() for condition, b in conditions.items()
                for value, r in b["by"][tag].items()]
        parts.append("<details><summary>By " + tag.replace("_", " ") + "</summary>" + table(
            ["Model", "Condition", tag.replace("_", " ").capitalize(), "Graded rows", "Passed", "Row rate", "Groups",
             "Group rate"], rows) + "</details>")

    def script(value):
        return json.dumps(value, ensure_ascii=False).replace("<", r"\u003c")

    # Split the template first: an answer that spells one of the two markers must stay an answer.
    head, rest = VIEWER.split("CASESHERE")
    middle, tail = rest.split("PICTURESHERE")
    return "".join(parts + [head, script(cases), middle, script(pictures), tail])


def write(folder, results, cases, pictures, info, seed=SEED):
    """Write scores.csv, summary.json and results.html into `folder` and nowhere else.

    Returns the summary.
    """
    summary = summarize(results, info, seed)
    with atomic_text(folder / "scores.csv") as stream:
        writer = csv.DictWriter(stream, FIELDS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    atomic(folder / "summary.json", summary)
    with atomic_text(folder / "results.html") as stream:
        stream.write(page(summary, cases, pictures))
    return summary
