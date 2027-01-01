"""Paired, equal-domain comparisons for the supplemental debugging suite."""
import itertools
from statistics import mean


def compare(a, b, domains):
    # Exhaust the 2^8 ordered resamples within the four fixed two-case domains.
    delta = {key: int(b[key]["verified"]) - int(a[key]["verified"]) for key in a}
    choices = [keys for keys in domains.values() for _ in keys]
    draws = sorted(mean(delta[k] for k in sample) for sample in itertools.product(*choices))
    return dict(delta=mean(delta.values()), low=draws[int(.025 * len(draws))], high=draws[int(.975 * len(draws))],
                gains=[k for k, d in delta.items() if d > 0], losses=[k for k, d in delta.items() if d < 0])


def summarize(rows, cases, participants):
    domains = {}
    for c in cases:
        domains.setdefault(c["domain"], []).append(c["id"])
    expected = {c["id"]: c["domain"] for c in cases}
    if len(expected) != 8 or sorted(map(len, domains.values())) != [2]*4 or set(rows) != set(participants):
        raise ValueError("incomplete cohort")
    models = {}
    for label, data in rows.items():
        if {k: r["domain"] for k, r in data.items() if r["case"] == k} != expected or len(data) != 8:
            raise ValueError("incomplete or mismatched cases")
        rates = {d: mean(int(data[k]["verified"]) for k in keys) for d, keys in domains.items()}
        totals = {k: sum(row[k] for row in data.values()) for k in
                  ("verified", "functional", "reproduced", "retested", "revised", "tokens", "seconds", "calls")}
        models[label] = dict(**totals, rate=mean(rates.values()), domains=rates, cases=data)
    pairs = [dict(first=a, second=b, **compare(rows[a], rows[b], domains))
             for a, b in itertools.combinations(participants, 2)]
    return dict(models=models, pairs=pairs, metric="verified repair", exploratory=True,
                interval="paired exact enumeration of 256 stratified bootstrap draws")


def markdown(result):
    def table(header, rows):
        return ["| " + " | ".join(map(str, row)) + " |" for row in [header, ["---"]*len(header), *rows]]
    def gap(p):
        return f"{p['delta']*100:+.1f} [{p['low']*100:+.1f}, {p['high']*100:+.1f}]"
    versus = {p["second"]: p for p in result["pairs"] if p["first"] == "base"}
    text = ["# Marine robotics interactive debugging", "",
            ("**Public examples.** Use these scores only to check the workflow." if result["examples"]
             else "Results on the pinned private suite."), "",
            "Supplemental diagnostic only. These results are separate from model selection.",
            "A verified repair requires code inspection and reproduction before editing, a successful public "
            "retest after the last edit, passing private checks and a submitted answer. Functional counts "
            "changed solutions passing both suites regardless of process.", "",
            "Each model attempted eight cases. Times include model turns and tools, excluding model loading, "
            "probes, downtime and final grading. Differences are percentage points versus the base model.", ""]
    text += table(["Model", "Verified", "Functional", "Revised after failure", "Calls", "Minutes", "Δ [95% interval]"],
                  [[label, m["verified"], m["functional"], m["revised"], m["calls"],
                    round(m["seconds"]/60, 1), gap(versus[label]) if label != "base" else "—"]
                   for label, m in result["models"].items()])
    text += ["", "## Case outcomes", "",
             "V means verified, F means functional only, and × means the repair failed.", ""]
    models = result["models"]
    text += table(["Case", *models], [[case, *["V" if r["verified"] else "F" if r["functional"] else "×"
                                               for r in (m["cases"][case] for m in models.values())]]
                                      for case in models["base"]["cases"]])
    text += ["", "## Gains and regressions against the base model", ""]
    text += table(["Model", "Gains", "Regressions"],
                  [[m, ", ".join(p["gains"]) or "—", ", ".join(p["losses"]) or "—"] for m, p in versus.items()])
    text += ["", "The four domains have equal weight. Paired 95% bootstrap intervals resample the two cases "
             "in each domain with replacement, enumerating all 256 ordered draws. They may collapse even "
             "when generalization is uncertain. Intervals are exploratory and unadjusted for multiple comparisons. "
             "Eight synthetic Python problems cannot establish field performance, multimodal tool use or general "
             "coding ability. The JSON gives each case outcome and all model pairs.", ""]
    return "\n".join(text)
