"""Markdown report of one run, for the supervisor or for the thesis appendix."""
from .evaluator import scores_by_attribute, weighted_score
from .schema import ATTRIBUTES


def build_report(run: dict, weights: dict) -> str:
    req, s, arch, ev = run["requirements"], run["settings"], run["architecture"], run["evaluation"]
    sc = scores_by_attribute(ev["judge"])
    out = [f"# Architecture decision support report — {req['system_name']}", ""]
    if run.get("demo_mode"):
        out += ["> **DEMO MODE: this output is synthetic and was not produced by an LLM.**", ""]
    out += [f"- Run: `{run['run_id']}`",
            f"- Scenario: {req.get('scenario_label', '')} ({req.get('complexity_level', '')})",
            f"- Generator: {s['provider']} / {s['model']} (temperature {s['temperature']})",
            f"- Judge: {s.get('judge_provider', s['provider'])} / {s['judge_model']}",
            "", "## Requirements", "", req["description"], "", "**Functional**", ""]
    out += [f"- F{i}: {t}" for i, t in enumerate(req["functional_requirements"], 1)]
    out += ["", "**Non-functional**", ""]
    out += [f"- Q{i}: {t}" for i, t in enumerate(req["non_functional_requirements"], 1)]
    out += ["", f"## Recommended architecture: {arch['name']} ({arch['style']})", "", arch["summary"],
            "", "**Components**", ""]
    out += [f"- {c['name']} ({c.get('technology') or 'n/a'}): {c['responsibility']}" for c in arch["components"]]
    out += ["", "**Decisions**", ""]
    for d in arch["decisions"]:
        out.append(f"- *{d['category']}*: {d['choice']} — {d['rationale']} "
                   f"(serves {', '.join(d['requirements_addressed']) or 'nothing'}; "
                   f"trade-offs: {d['trade_offs']})")
    if arch["assumptions"]:
        out += ["", "**Assumptions stated by the model**", ""] + [f"- {a}" for a in arch["assumptions"]]
    if arch["main_risks"]:
        out += ["", "**Main risks**", ""] + [f"- {r}" for r in arch["main_risks"]]
    if arch["rejected_options"]:
        out += ["", "**Options considered and rejected**", ""]
        out += [f"- {o['option']}: {o['reason']}" for o in arch["rejected_options"]]
    out += ["", "## Evaluation", "",
            f"- Weighted score: {weighted_score(sc, weights)}/5 (weights: "
            + ", ".join(f"{a}={weights.get(a, 0)}" for a in ATTRIBUTES) + ")",
            f"- Requirement coverage: {ev['coverage']['percent']}%"
            + (f" (not addressed: {', '.join(ev['coverage']['missing'])})" if ev["coverage"]["missing"] else ""),
            "", "**Judge scores**", ""]
    out += [f"- {x['attribute']}: {x['score']}/5 — {x['justification']}" for x in ev["judge"]["scores"]]
    if run.get("baseline"):
        b = run["baseline"]
        out += ["", "## Unstructured baseline", "", b["text"], "", "**Judge scores**", ""]
        out += [f"- {x['attribute']}: {x['score']}/5" for x in b["judge"]["scores"]]
    out += ["", "*LLM-based scores are preliminary and should be validated against expert judgement.*"]
    return "\n".join(out)
