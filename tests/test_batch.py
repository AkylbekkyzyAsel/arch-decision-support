import json
from pathlib import Path

import pandas as pd
import pytest

from advisor import batch
from advisor.pipeline import StepError

ROOT = Path(__file__).resolve().parent.parent


def _plan(tmp_path, **over):
    plan = {"name": "t", "judge": {"provider": "demo", "model": "demo"},
            "generators": [{"provider": "demo", "model": "demo"}],
            "scenarios": ["booking_basic", str(ROOT / "experiments/scenarios/booking_basic_users_5000.json")],
            "repeats": 2, "baseline": True}
    plan.update(over)
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    return batch.load_plan(path)


def test_invalid_plan_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown provider"):
        _plan(tmp_path, generators=[{"provider": "nope", "model": "x"}])
    with pytest.raises(ValueError, match="no such file"):
        _plan(tmp_path, scenarios=["missing.json"])


def test_run_resume_and_export(tmp_path):
    plan = _plan(tmp_path)
    runs_dir = tmp_path / "runs"
    assert len(batch.cells(plan)) == 4

    first = batch.run_plan(plan, runs_dir, log=lambda *_: None, max_cells=3)
    assert first["done"] == 3
    second = batch.run_plan(plan, runs_dir, log=lambda *_: None)   # resumes: only 1 left
    assert second["done"] == 1
    assert batch.run_plan(plan, runs_dir, log=lambda *_: None)["done"] == 0

    paths = batch.export_tables(plan, runs_dir)
    rows = pd.read_csv(paths["runs"])
    assert len(rows) == 4 and rows["structured_minus_baseline"].notna().all()
    summary = pd.read_csv(paths["summary"])
    assert set(summary["runs"]) == {2} and set(summary["style_agreement"]) == {1.0}
    # the one-variable variant (100 -> 5,000 users) changes the demo recommendation
    assert summary["modal_style"].nunique() == 2
    sens = pd.read_csv(paths["sensitivity"], index_col=0)
    assert list(sens.columns) == ["booking_basic_v1", "booking_basic_users5000_v1"]


def test_judge_quota_stops_and_generator_quota_skips(tmp_path, monkeypatch):
    plan = _plan(tmp_path, generators=[{"provider": "demo", "model": "a"},
                                       {"provider": "demo", "model": "b"}], baseline=False)
    calls = []

    def fake_run_once(req, provider, model, *a, **k):
        calls.append(model)
        if model == "a":
            raise StepError("Generation", RuntimeError("API error 429 quota exceeded"))
        raise StepError("Evaluation (judge)", RuntimeError("429 rate limit"))

    monkeypatch.setattr(batch, "run_once", fake_run_once)
    stats = batch.run_plan(plan, tmp_path / "runs", log=lambda *_: None)
    assert stats["stopped"] and calls == ["a", "b"]
    assert (tmp_path / "runs/batch/t/failures.log").read_text(encoding="utf-8").count("\n") == 2
