"""Evaluation: automatic requirement coverage + scenario-based LLM judge + weighting."""
import json
import re

from pydantic import ValidationError

from . import demo
from .generator import numbered
from .llm_client import complete
from .prompts import architecture_to_markdown, judge_prompts
from .schema import ATTRIBUTES, JudgeResult
from .util import extract_json


def coverage(all_ids: list[str], alt: dict) -> dict:
    """Which requirements are cited by at least one decision; flags invented IDs."""
    cited = set()
    for d in alt["decisions"]:
        for ref in d["requirements_addressed"]:
            cited.update(re.findall(r"[FQ]\d+", ref.upper()))
    known = set(all_ids)
    covered = [i for i in all_ids if i in cited]
    return {"covered": covered,
            "missing": [i for i in all_ids if i not in cited],
            "unknown_refs": sorted(cited - known),
            "percent": round(100 * len(covered) / len(all_ids), 1) if all_ids else 0.0}


def judge_architecture(req: dict, architecture_text: str, provider: str, model: str,
                       temperature: float = 0.0, api_key: str | None = None) -> JudgeResult:
    if provider == "demo":
        return JudgeResult.model_validate(demo.demo_judge(req, architecture_text))
    system, user = judge_prompts(req, numbered(req), architecture_text)
    last_error = None
    for _ in range(2):
        prompt = user if last_error is None else (
            f"{user}\n\nYour previous answer was rejected: {last_error}\n"
            "Return the corrected JSON only.")
        text = complete(provider, model, system, prompt, temperature,
                        json_mode=True, api_key=api_key)
        try:
            return JudgeResult.model_validate(extract_json(text))
        except (json.JSONDecodeError, ValidationError) as e:
            last_error = str(e)[:600]
    raise RuntimeError(f"The judge did not return a valid evaluation: {last_error}")


def evaluate_architecture(req: dict, arch: dict, provider: str, judge_model: str,
                          api_key: str | None = None) -> dict:
    """Coverage (automatic) + scenario-based judge scores for ONE architecture."""
    judge = judge_architecture(req, architecture_to_markdown(arch), provider, judge_model,
                               api_key=api_key)
    return {"coverage": coverage(numbered(req)["all_ids"], arch), "judge": judge.model_dump()}


def scores_by_attribute(judge: dict) -> dict:
    return {s["attribute"]: s["score"] for s in judge["scores"]}


def weighted_score(scores: dict, weights: dict) -> float:
    total_w = sum(weights.get(a, 0) for a in ATTRIBUTES)
    if total_w == 0:  # all weights zero -> treat as equal
        weights, total_w = {a: 1 for a in ATTRIBUTES}, len(ATTRIBUTES)
    return round(sum(scores[a] * weights.get(a, 0) for a in ATTRIBUTES) / total_w, 2)
