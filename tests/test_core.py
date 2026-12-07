import json
import os

import pytest
from pydantic import ValidationError

from advisor import config, demo, evaluator, generator, llm_client
from advisor.experiments import consistency_report, history_dataframe, requirements_from_example
from advisor.generator import generate_architecture, numbered
from advisor.pipeline import run_once
from advisor.schema import ATTRIBUTES, JudgeResult, normalize_style
from advisor.storage import load_runs
from advisor.util import extract_json
from examples import EXAMPLES

REQ = requirements_from_example(EXAMPLES["booking_resilient"])


def test_numbering_matches_form_preview():
    ids = numbered(REQ)
    assert ids["functional"][0][0] == "F1" and ids["non_functional"][0][0] == "Q1"
    assert len(ids["all_ids"]) == len(REQ["functional_requirements"]) + len(REQ["non_functional_requirements"])


def test_extract_json_handles_fences_and_prose():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"a": 2} Hope this helps') == {"a": 2}


def test_style_normalization():
    assert normalize_style("Microservices architecture") == "microservices"
    assert normalize_style("Modular Monolith") == "modular_monolith"
    assert normalize_style("event-driven") == "event_driven"
    assert normalize_style("something else") == "hybrid"


def test_judge_requires_all_attributes():
    with pytest.raises(ValidationError):
        JudgeResult.model_validate({"scores": [
            {"attribute": "security", "scenario": "s", "justification": "j", "score": 4}]})
    with pytest.raises(ValidationError):
        JudgeResult.model_validate({"scores": [
            {"attribute": a, "scenario": "s", "justification": "j", "score": 9} for a in ATTRIBUTES]})


def test_coverage_flags_invented_ids_and_parses_lists():
    alt = {"decisions": [{"requirements_addressed": ["F1, F2", "Q99"]}]}
    c = evaluator.coverage(["F1", "F2", "Q1"], alt)
    assert c["covered"] == ["F1", "F2"] and c["missing"] == ["Q1"] and c["unknown_refs"] == ["Q99"]


def test_weighted_score():
    s = {a: 3 for a in ATTRIBUTES}
    s["scalability"] = 5
    assert evaluator.weighted_score(s, {a: 1 for a in ATTRIBUTES}) == 3.4
    assert evaluator.weighted_score(s, {a: 0 for a in ATTRIBUTES}) == 3.4   # all zero -> equal
    assert evaluator.weighted_score(s, {"scalability": 1}) == 5.0


def test_generation_retries_on_invalid_json(monkeypatch):
    good = json.dumps(demo.demo_architecture(REQ))
    replies = iter(["not json at all", good])
    monkeypatch.setattr(generator, "complete", lambda *a, **k: next(replies))
    assert generate_architecture(REQ, "groq", "x").decisions


def test_generation_gives_up_after_two_failures(monkeypatch):
    monkeypatch.setattr(generator, "complete", lambda *a, **k: "garbage")
    with pytest.raises(generator.GenerationError):
        generate_architecture(REQ, "groq", "x")


def test_demo_pipeline_saves_runs_and_shows_sensitivity(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in ["booking_basic", "booking_resilient"]:
        run_once(requirements_from_example(EXAMPLES[key]), "demo", "demo", "demo", "demo", 0.7)
    runs = load_runs(tmp_path / "runs")
    assert len(runs) == 2
    df = history_dataframe(runs, {a: 3 for a in ATTRIBUTES})
    assert df.loc[df.scenario == "booking_basic_v1", "style"].iloc[0] != \
           df.loc[df.scenario == "booking_resilient_v1", "style"].iloc[0]


def test_consistency_report():
    a = demo.demo_architecture(REQ)
    rep = consistency_report([a, a, a], numbered(REQ)["all_ids"])
    assert rep["style_agreement"] == 1.0 and rep["runs"] == 3


def test_load_local_keys(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "already-set")
    (tmp_path / "keys").write_text("# comment\ngemini_api_key= abc \nGROQ_API_KEY=other\n", encoding="utf-8")
    loaded = config.load_local_keys(tmp_path)
    assert loaded == ["GEMINI_API_KEY"]
    assert os.environ["GEMINI_API_KEY"] == "abc" and os.environ["GROQ_API_KEY"] == "already-set"


# ----------------------------------------------------------------------------
# LLM client (HTTP mocked, no network)
# ----------------------------------------------------------------------------
class FakeResponse:
    def __init__(self, status, data, headers=None):
        self.status_code, self._data, self.headers = status, data, headers or {}
        self.text = json.dumps(data)

    def json(self):
        return self._data


def _ok(text):
    return FakeResponse(200, {"choices": [{"message": {"content": text}}],
                              "usage": {"prompt_tokens": 10, "completion_tokens": 2}})


def test_openai_compat_drops_unsupported_temperature(monkeypatch):
    bodies = []
    replies = iter([FakeResponse(400, {"error": {"message": "Unsupported value: 'temperature'"}}),
                    _ok("<think>hmm</think>hello")])

    def fake_post(url, json, headers, timeout):
        bodies.append(dict(json))
        assert headers["Authorization"] == "Bearer k" and url.endswith("/chat/completions")
        return next(replies)

    monkeypatch.setattr(llm_client.requests, "post", fake_post)
    assert llm_client.complete("groq", "m", "s", "u", api_key="k", json_mode=True) == "hello"
    assert "temperature" in bodies[0] and "temperature" not in bodies[1]
    assert llm_client.LAST_CALL["temperature_applied"] is False
    assert llm_client.LAST_CALL["usage"]["prompt_tokens"] == 10


def test_openai_compat_retries_rate_limit(monkeypatch):
    replies = iter([FakeResponse(429, {"error": {"message": "slow down"}}, {"retry-after": "0"}),
                    _ok("ok")])
    monkeypatch.setattr(llm_client.requests, "post", lambda *a, **k: next(replies))
    assert llm_client.complete("openrouter", "m:free", "s", "u", api_key="k") == "ok"


def test_missing_key_gives_clear_error(monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    with pytest.raises(llm_client.LLMError, match="No API key"):
        llm_client.complete("mistral", "m", "s", "u")


def test_anthropic_temperature_fallback(monkeypatch):
    replies = iter([FakeResponse(400, {"error": {"message": "temperature is not supported"}}),
                    FakeResponse(200, {"content": [{"type": "text", "text": "ok"}],
                                       "usage": {"input_tokens": 5, "output_tokens": 1}})])
    monkeypatch.setattr(llm_client.requests, "post", lambda *a, **k: next(replies))
    assert llm_client.complete("anthropic", "m", "s", "u", api_key="k") == "ok"
    assert llm_client.LAST_CALL["temperature_applied"] is False
