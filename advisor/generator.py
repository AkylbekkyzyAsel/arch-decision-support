"""Requirements -> LLM (structured prompt) -> one validated architecture."""
import json

from pydantic import ValidationError

from . import demo
from .llm_client import complete
from .prompts import baseline_prompts, structured_prompts
from .schema import Architecture
from .util import extract_json


class GenerationError(RuntimeError):
    pass


def numbered(req: dict) -> dict:
    """Give requirements stable IDs (F1.., Q1..), matching the intake form preview."""
    functional = [(f"F{i}", t) for i, t in enumerate(req["functional_requirements"], 1)]
    non_functional = [(f"Q{i}", t) for i, t in enumerate(req["non_functional_requirements"], 1)]
    return {"functional": functional, "non_functional": non_functional,
            "all_ids": [i for i, _ in functional + non_functional]}


def generate_architecture(req: dict, provider: str, model: str, temperature: float = 0.7,
                          api_key: str | None = None) -> Architecture:
    ids = numbered(req)
    if provider == "demo":
        return Architecture.model_validate(demo.demo_architecture(req))

    system, user = structured_prompts(req, ids)
    last_error = None
    for _ in range(2):  # one retry, feeding the validation error back to the model
        prompt = user if last_error is None else (
            f"{user}\n\nYour previous answer was rejected: {last_error}\n"
            "Return the corrected JSON only.")
        text = complete(provider, model, system, prompt, temperature,
                        json_mode=True, api_key=api_key)
        try:
            return Architecture.model_validate(extract_json(text))
        except (json.JSONDecodeError, ValidationError) as e:
            last_error = str(e)[:600]
    raise GenerationError(f"The model did not return valid structured output: {last_error}")


def generate_baseline(req: dict, provider: str, model: str, temperature: float = 0.7,
                      api_key: str | None = None) -> str:
    """Unstructured comparison condition: plain prompt, free-text answer."""
    if provider == "demo":
        return demo.demo_baseline_text()
    system, user = baseline_prompts(req, numbered(req))
    return complete(provider, model, system, user, temperature, api_key=api_key)
