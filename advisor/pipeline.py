"""One run = requirements -> generate one architecture -> evaluate it -> save.

Used by the UI and reusable by a future batch script."""
import uuid
from datetime import datetime

from .evaluator import evaluate_architecture
from .generator import generate_architecture
from .llm_client import LAST_CALL
from .storage import save_run

SCHEMA_VERSION = 2


class StepError(RuntimeError):
    """A pipeline step failed; `.step` says which one."""

    def __init__(self, step: str, original: Exception):
        super().__init__(str(original))
        self.step = step


def new_run_id(scenario_id: str) -> str:
    return f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{scenario_id}-{uuid.uuid4().hex[:4]}"


def run_once(requirements: dict, provider: str, model: str, judge_provider: str,
             judge_model: str, temperature: float, api_keys: dict | None = None,
             progress=None, save: bool = True) -> dict:
    keys = api_keys or {}
    if progress:
        progress(0.05, "Generating architecture…")
    try:
        arch = generate_architecture(requirements, provider, model, temperature,
                                     keys.get(provider) or None)
    except Exception as exc:
        raise StepError("Generation", exc) from exc
    # The generator's call, not the judge's (LAST_CALL is overwritten by the next call).
    temperature_applied = LAST_CALL["temperature_applied"]
    gen_stats = {"seconds": LAST_CALL["seconds"], "usage": dict(LAST_CALL["usage"])}

    if progress:
        progress(0.6, "Evaluating architecture…")
    try:
        evaluation = evaluate_architecture(requirements, arch.model_dump(), judge_provider,
                                           judge_model, keys.get(judge_provider) or None)
    except Exception as exc:
        raise StepError("Evaluation (judge)", exc) from exc

    run = {
        "schema_version": SCHEMA_VERSION,
        "run_id": new_run_id(requirements["scenario_id"]),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "demo_mode": provider == "demo",
        "settings": {"provider": provider, "model": model,
                     "judge_provider": judge_provider, "judge_model": judge_model,
                     "temperature": temperature, "temperature_applied": temperature_applied},
        "requirements": requirements,
        "architecture": arch.model_dump(),
        "evaluation": evaluation,
        "generation_stats": gen_stats if provider != "demo" else None,
        "baseline": None,
    }
    if save:
        save_run(run)
    if progress:
        progress(1.0, "Done")
    return run
