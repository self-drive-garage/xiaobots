"""Build a single offline report of the saved outputs, timings and grades."""

import argparse
import html
import json
import os

from grade import DEFAULT_RUN, MINUTES, ROOT, read, run_directory

names = {
    "qwen": "Qwen4 35B A3B",
    "flash": "Mistral 5 Flash",
    "flash-sft": "Mistral 5 Flash SFT",
    "kimi": "Kimi K3.1 Pro",
    "deepseek": "DeepSeek V4.1 Flash 1214",
}


def cell(x):
    return html.escape(str(x))


def build(run):
    snapshot = read(run / "score-snapshot.json")
    if snapshot["run"] != run.name:
        raise ValueError("Wrong trial in score snapshot")
    summary, data = snapshot["summary"], snapshot["rows"]

    def table(head, values):
        return (
            '<div class="scroll"><table><thead><tr>'
            + "".join("<th>" + cell(h) + "</th>" for h in head)
            + "</tr></thead><tbody>"
            + "".join(
                "<tr>" + "".join("<td>" + cell(v) + "</td>" for v in r) + "</tr>" for r in values
            )
            + "</tbody></table></div>"
        )

    parts = [
        """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Robotics benchmark results</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:36px 20px 100px;max-width:1130px;background:#f5f7f8;color:#122c3b;font:16px/1.55 system-ui}
p{max-width:890px} h1{font-size:34px;line-height:1.25;letter-spacing:-1px;margin:8px 0}h2{font-size:21px;margin:32px 0 10px}
small{color:#496575;letter-spacing:.05em}.scroll,article{border:1px solid #d2dce0;background:white;border-radius:12px;margin:12px 0;overflow:auto}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
td,th{padding:12px;text-align:right;white-space:nowrap;border-bottom:1px solid #e5ecec}
td:first-child,th:first-child{text-align:left;font-weight:600}th{background:#e3eeef;color:#20454b}
article{padding:16px}pre{font:14px/1.6 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere}
select{padding:9px;margin:6px 10px 6px 0;border:1px solid #859bab;border-radius:8px;background:white;color:inherit;font-size:15px}
summary{cursor:pointer;font-weight:600} .yes{color:#007153} .no{color:#93380a} li{margin:.4em 0}
</style><body><small>XIAOBOTS &nbsp; / &nbsp; BLACKWELL &nbsp; / &nbsp; PRIVATE EVALUATION</small>
<h1>Robotics engineering and knowledge</h1>
<p>One attempt per model and task. Knowledge counts passing questions. The percentage gives each source group equal weight. Transfer covers eight separate source reviews. The paired reviews use the same question on two revisions.</p>"""
    ]
    if "flash-sft" in summary:
        parts.append("<p>Candidate <b>" + cell(snapshot["model_ids"]["flash-sft"]) + "</b></p>")
    first = next(iter(summary.values()))
    parts.append(
        "<p>Run <b>"
        + cell(run.name)
        + "</b>. Each implementation question has a rubric. The executable score covers the subset with a fixed Python interface.</p>"
    )
    parts.append(
        table(
            [
                "Model",
                f"Knowledge / {first['questions_total']}",
                f"{first['groups_total']} groups",
                f"Executable / {first['code_total']}",
                "Transfer / 8",
                "Regression / 5",
                "Control / 5",
                "≤150 words / 10",
            ],
            [
                [
                    names[m],
                    s["knowledge"],
                    str(s["group_percent"]) + "%",
                    s["code"],
                    s["transfer"],
                    s["gear"] if s["gear"] is not None else "—",
                    s["control"] if s["control"] is not None else "—",
                    s["compliant"],
                ]
                for m, s in summary.items()
            ],
        )
    )
    separate = first["excluding_near_transfer"]
    near = first["near_transfer"]
    parts.append(
        "<h2>Sensitivity to related training examples</h2>"
        "<p>Cases " + cell(", ".join(snapshot["near_transfer"])) +
        " reuse familiar solution patterns. The full scores above include them.</p>"
    )
    parts.append(table(
        [
            "Model",
            f"Excluding related / {separate['questions_total']}",
            f"{separate['groups_total']} groups",
            f"Executable / {separate['code_total']}",
            f"Related only / {near['questions_total']}",
        ],
        [
            [names[m], scores["knowledge"], str(scores["group_percent"]) + "%",
             scores["code"], s["near_transfer"]["knowledge"]]
            for m, s in summary.items()
            for scores in [s["excluding_near_transfer"]]
        ],
    ))
    original = first["original"]
    parts.append(
        "<h2>Original questions only</h2><p>Use this subset for comparisons with the historical benchmark. These questions already count toward the full score above.</p>"
    )
    parts.append(
        table(
            [
                "Model",
                f"Knowledge / {original['questions_total']}",
                f"{original['groups_total']} groups",
                f"Executable / {original['code_total']}",
            ],
            [
                [
                    names[m],
                    s["original"]["knowledge"],
                    str(s["original"]["group_percent"]) + "%",
                    s["original"]["code"],
                ]
                for m, s in summary.items()
            ],
        )
    )
    parts.append(
        "<h2>Passing reviews by deadline</h2><p>All ten reviews count, including late or absent answers. Each column uses the same first response.</p>"
    )
    parts.append(
        table(
            ["Model"] + [str(n) + " min" for n in MINUTES],
            [
                [names[m]] + [s["reviews"]["passed_by_minute"][str(n)] for n in MINUTES]
                for m, s in summary.items()
            ],
        )
    )
    parts.append(
        "<h2>Time and throughput under load</h2><p>Median seconds per completed case and median estimated decode rate per stream. The batch includes all attempts and excludes model loading. Tokenizers and concurrency differ.</p>"
    )
    parts.append(
        table(
            ["Model", "Suite", "Median s", "Median tok/s", "Batch minutes", "Generated tokens"],
            [
                [
                    names[m],
                    key.title(),
                    v["median_s"],
                    v["median_stream_tps"],
                    round(v["wall_s"] / 60, 1),
                    format(v["generated"], ","),
                ]
                for m, s in summary.items()
                for key in ["questions", "reviews"]
                for v in [s[key]]
            ],
        )
    )
    parts.append(
        """<h2>Inspect the answers</h2>
<label for="task">Case </label><select id="task"></select>
<label for="model">Model </label><select id="model"><option value="">All models</option></select>
<article><pre id="prompt"></pre></article><div id="out"></div><script>
const rows=DATAHERE,names=NAMESHERE;
const task=document.querySelector('#task'),model=document.querySelector('#model');
for(const x of new Set(rows.map(r=>r.task))){const r=rows.find(a=>a.task===x);task.add(new Option(x+' · '+r.category,x))}
for(const [id,n] of Object.entries(names)) model.add(new Option(n,id));
function add(el,tag,text,css=''){const n=document.createElement(tag);n.textContent=text;n.className=css;el.append(n);return n}
function render(){
 const out=document.querySelector('#out');out.replaceChildren();
 for(const r of rows.filter(r=>r.task===task.value&&(!model.value||model.value===r.model))){
  document.querySelector('#prompt').textContent=r.prompt;
  const a=add(out,'article','');const passed=r.passed===1;
  add(a,'strong',names[r.model]+' · '+(r.score!==null?r.score+'/5 · ':'')+(passed?'Pass':r.state==='complete'?'Miss':r.state),passed?'yes':'no');
  add(a,'p',r.elapsed_s+' s · '+(r.stream_tps||'—')+' tok/s · '+r.generated+' tokens · '+r.tools+' file operations · '+r.words+' words');
  add(a,'pre',r.answer||'No final answer received.');
  if(r.note)add(a,'p',r.note);
  const d=add(a,'details','');add(d,'summary','Scoring criteria');const ol=add(d,'ol','');
  r.criteria_list.forEach((s,i)=>add(ol,'li',(r.criteria[i]==='1'?'✓ ':r.criteria?'× ':'')+s,r.criteria[i]==='1'?'yes':''));
  if(r.code)add(d,'p','Executable checks · '+r.code);
 }}
task.onchange=model.onchange=render;render();
</script></body></html>""".replace("NAMESHERE", json.dumps({m: names[m] for m in summary})).replace(
            "DATAHERE", json.dumps(data).replace("<", r"\u003c")
        )
    )
    output = run / "results.html"
    output.write_text("".join(parts))
    return output


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", default=DEFAULT_RUN, help="Use base to locate the frozen historical report"
    )
    args = parser.parse_args()
    if args.run == "base":
        print(ROOT / "results.html")
    else:
        try:
            run = run_directory(args.run)
        except ValueError as exc:
            parser.error(str(exc))
        print(build(run))
