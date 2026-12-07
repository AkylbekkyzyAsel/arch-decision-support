"""Prompt templates. The structured prompt is the thesis' main intervention;
the baseline prompt is the unstructured comparison condition."""
import json

from .schema import ATTRIBUTES, Architecture, JudgeResult

GENERATION_SYSTEM = """You are an experienced software architect.
Design ONE architecture: the single option you would recommend for this system.
Rules:
1. Base every decision on the given requirements and cite the requirement IDs
   (F1, Q2, ...) it serves in "requirements_addressed".
2. Make sure every requirement is addressed by at least one decision.
3. If you rely on any information that is NOT in the requirements (traffic
   patterns, team skills, budget, cloud provider, ...), list it under
   "assumptions" instead of silently inventing it.
4. For every decision state the trade-offs, and mention the main risks.
5. In "rejected_options" list up to 3 other architecture options you considered
   and, in one sentence each, why you did not choose them.
6. Return ONLY a JSON object that matches this JSON schema, with no extra text:
{schema}
"""

BASELINE_SYSTEM = "You are a helpful assistant."

JUDGE_SYSTEM = """You are an independent software architecture reviewer using a
scenario-based evaluation inspired by ATAM. You receive the system requirements
and ONE architecture description. For each quality attribute in
{attributes}:
 1. write one concrete quality scenario derived from the requirements
    (stimulus and expected response);
 2. judge how well the architecture, AS DESCRIBED, would satisfy it;
 3. give an integer score from 1 to 5:
    1 = not addressed or likely to fail, 2 = weak, 3 = partially addressed,
    4 = well addressed, 5 = well addressed with an explicit mechanism and
    acknowledged trade-offs.
Score only what is stated in the description; do not credit mechanisms that are
merely implied. "reliability" covers availability, data consistency and
recovery. If the requirements do not mention an attribute, assess it against
general good practice and say so in the justification.
Return ONLY a JSON object matching this JSON schema, with no extra text:
{schema}
"""


def format_requirements(req: dict, ids: dict) -> str:
    lines = [f"System: {req['system_name']}", req["description"].strip(), "",
             "Functional requirements:"]
    lines += [f"- {rid}: {text}" for rid, text in ids["functional"]]
    lines += ["", "Non-functional requirements:"]
    lines += [f"- {rid}: {text}" for rid, text in ids["non_functional"]]
    return "\n".join(lines)


def structured_prompts(req: dict, ids: dict) -> tuple[str, str]:
    system = GENERATION_SYSTEM.replace(
        "{schema}", json.dumps(Architecture.model_json_schema()))
    user = (f"{format_requirements(req, ids)}\n\n"
            "Recommend the best architecture for this system.")
    return system, user


def baseline_prompts(req: dict, ids: dict) -> tuple[str, str]:
    user = (f"{format_requirements(req, ids)}\n\n"
            "Suggest a software architecture for this system.")
    return BASELINE_SYSTEM, user


def judge_prompts(req: dict, ids: dict, architecture_text: str) -> tuple[str, str]:
    system = (JUDGE_SYSTEM.replace("{attributes}", ", ".join(ATTRIBUTES))
              .replace("{schema}", json.dumps(JudgeResult.model_json_schema())))
    user = (f"REQUIREMENTS\n{format_requirements(req, ids)}\n\n"
            f"ARCHITECTURE DESCRIPTION\n{architecture_text}")
    return system, user


def architecture_to_markdown(arch: dict) -> str:
    """Plain-text rendering of the architecture, used as input for the judge.
    Rejected options are left out on purpose: the judge scores what is proposed."""
    out = [f"Name: {arch['name']}", f"Style: {arch['style']}", f"Summary: {arch['summary']}",
           "", "Components:"]
    out += [f"- {c['name']} ({c.get('technology') or 'n/a'}): {c['responsibility']}"
            for c in arch["components"]]
    out += ["", "Decisions:"]
    for d in arch["decisions"]:
        out.append(f"- [{d['category']}] {d['choice']} — {d['rationale']} "
                   f"(serves: {', '.join(d['requirements_addressed']) or 'none'}; "
                   f"trade-offs: {d['trade_offs']})")
    if arch.get("assumptions"):
        out += ["", "Assumptions:"] + [f"- {a}" for a in arch["assumptions"]]
    if arch.get("main_risks"):
        out += ["", "Main risks:"] + [f"- {r}" for r in arch["main_risks"]]
    return "\n".join(out)
