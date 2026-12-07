"""Every run is saved as JSON so experiments are reproducible and comparable later."""
import json
from datetime import datetime
from pathlib import Path

RUNS_DIR = Path("runs")


def save_run(run: dict, runs_dir: Path = RUNS_DIR) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{run['run_id']}.json"
    path.write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_runs(runs_dir: Path = RUNS_DIR) -> list[dict]:
    runs = []
    if runs_dir.exists():
        for p in sorted(runs_dir.glob("*.json"), reverse=True):
            try:
                runs.append(json.loads(p.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError):
                continue  # skip unreadable files
    return runs


def save_experiment(kind: str, data: dict, runs_dir: Path = RUNS_DIR) -> Path:
    """Experiment results that are not single runs (e.g. consistency) go to runs/experiments/."""
    out = runs_dir / "experiments"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{kind}.json"
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
