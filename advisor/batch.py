"""Batch experiments: run a plan (models x scenarios x repeats), resume after
interruptions, and export CSV tables for the thesis analysis.

A plan is a JSON file, e.g. experiments/pilot_free.json:

    {
      "name": "pilot_free",
      "judge": {"provider": "gemini", "model": "gemini-3.5-flash"},
      "generators": [{"provider": "groq", "model": "openai/gpt-oss-120b"}, ...],
      "scenarios": ["booking_basic", "booking_growth", "my_variants/users_5000.json"],
      "repeats": 3,
      "temperature": 0.7,
      "baseline": false,
      "pause_seconds": 2,
      "weights": {"maintainability": 3, "scalability": 3, ...}
    }

A scenario is a key of examples.EXAMPLES or a path (relative to the plan file) to a
JSON file with the same fields as an example (for one-variable variants).

Every run is saved in runs/ like a UI run, tagged with run["batch"] = {name, repeat},
so it also appears in the app's History tab. Running the same plan again skips the
cells that are already done.
"""
import itertools
import json
import statistics
import time
from collections import Counter
from pathlib import Path

import pandas as pd

from examples import EXAMPLES

from .evaluator import coverage, judge_architecture, scores_by_attribute, weighted_score
from .experiments import requirements_from_example
from .generator import generate_baseline, numbered
from .pipeline import StepError, run_once
from .providers import PROVIDERS
from .schema import ATTRIBUTES
from .storage import RUNS_DIR, load_runs, save_run

QUOTA_MARKERS = ("429", "quota", "rate limit", "resource_exhausted", "resource exhausted")


# ----------------------------------------------------------------------------
# Plan
# ----------------------------------------------------------------------------
def load_plan(path: str | Path) -> dict:
    path = Path(path)
    plan = json.loads(path.read_text(encoding="utf-8"))
    plan.setdefault("name", path.stem)
    plan.setdefault("repeats", 1)
    plan.setdefault("temperature", 0.7)
    plan.setdefault("baseline", False)
    plan.setdefault("pause_seconds", 0)
    plan.setdefault("weights", {a: 3 for a in ATTRIBUTES})
    plan["_dir"] = str(path.parent)
    validate_plan(plan)
    return plan


def validate_plan(plan: dict) -> None:
    problems = []
    for g in plan.get("generators", []) + [plan.get("judge") or {}]:
        if g.get("provider") not in PROVIDERS:
            problems.append(f"unknown provider: {g.get('provider')!r}")
        if not g.get("model"):
            problems.append(f"missing model for provider {g.get('provider')!r}")
    if not plan.get("generators"):
        problems.append("no generators")
    if not plan.get("scenarios"):
        problems.append("no scenarios")
    for s in plan.get("scenarios", []):
        try:
            scenario_requirements(s, plan.get("_dir", "."))
        except Exception as exc:  # noqa: BLE001 - report all plan problems at once
            problems.append(f"scenario {s!r}: {exc}")
    if problems:
        raise ValueError("Invalid plan: " + "; ".join(problems))


def scenario_requirements(scenario: str, base_dir: str = ".") -> dict:
    if scenario in EXAMPLES:
        return requirements_from_example(EXAMPLES[scenario])
    path = Path(base_dir) / scenario
    if not path.is_file():
        raise ValueError("not an example key and no such file")
    data = json.loads(path.read_text(encoding="utf-8"))
    data.setdefault("id", path.stem)
    data.setdefault("label", data["id"])
    data.setdefault("complexity_level", "custom")
    return requirements_from_example(data)


def label(g: dict) -> str:
    return f"{g['provider']}/{g['model']}"


def cells(plan: dict) -> list[dict]:
    """All (repeat, scenario, generator) cells. Repeat is the OUTER loop, so if a
    daily quota stops the batch, every model/scenario already has some results."""
    out = []
    for rep, scen, gen in itertools.product(range(1, plan["repeats"] + 1),
                                            plan["scenarios"], plan["generators"]):
        req = scenario_requirements(scen, plan["_dir"])
        out.append({"repeat": rep, "scenario": scen, "scenario_id": req["scenario_id"],
                    "generator": gen, "requirements": req})
    return out


def cell_key(generator_label: str, scenario_id: str, repeat: int) -> tuple:
    return (generator_label, scenario_id, repeat)


def done_keys(plan: dict, runs: list[dict]) -> set:
    keys = set()
    for r in runs:
        b = r.get("batch") or {}
        if b.get("name") == plan["name"]:
            s = r["settings"]
            keys.add(cell_key(f"{s['provider']}/{s['model']}",
                              r["requirements"]["scenario_id"], b["repeat"]))
    return keys


def requests_per_cell(plan: dict) -> int:
    return 4 if plan["baseline"] else 2


# ----------------------------------------------------------------------------
# Running
# ----------------------------------------------------------------------------
def _is_quota_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(m in text for m in QUOTA_MARKERS)


def run_plan(plan: dict, runs_dir: Path = RUNS_DIR, log=print, max_cells: int | None = None) -> dict:
    """Run every cell that is not done yet. Returns counts of done/failed/skipped cells."""
    judge = plan["judge"]
    todo_all = cells(plan)
    already = done_keys(plan, load_runs(runs_dir))
    todo = [c for c in todo_all
            if cell_key(label(c["generator"]), c["scenario_id"], c["repeat"]) not in already]
    n_done = len(todo_all) - len(todo)
    if max_cells is not None:
        todo = todo[:max_cells]
    log(f"Plan '{plan['name']}': {len(todo_all)} cells, {n_done} already done, "
        f"{len(todo)} to run now (~{len(todo) * requests_per_cell(plan)} requests).")

    exhausted: set[str] = set()   # generators that hit a quota in this invocation
    stats = {"done": 0, "failed": 0, "skipped": 0, "stopped": False}
    for n, c in enumerate(todo, 1):
        g = c["generator"]
        name = f"[{n}/{len(todo)}] {label(g)} | {c['scenario_id']} | repeat {c['repeat']}"
        if label(g) in exhausted:
            stats["skipped"] += 1
            continue
        try:
            run = run_once(c["requirements"], g["provider"], g["model"], judge["provider"],
                           judge["model"], plan["temperature"], save=False)
            if plan["baseline"]:
                try:
                    text = generate_baseline(c["requirements"], g["provider"], g["model"],
                                             plan["temperature"])
                except Exception as exc:
                    raise StepError("Baseline generation", exc) from exc
                try:
                    bj = judge_architecture(c["requirements"], text, judge["provider"], judge["model"])
                except Exception as exc:
                    raise StepError("Evaluation (judge)", exc) from exc
                run["baseline"] = {"text": text, "judge": bj.model_dump()}
            run["batch"] = {"name": plan["name"], "repeat": c["repeat"], "scenario": c["scenario"]}
            save_run(run, runs_dir)
            stats["done"] += 1
            log(f"{name}: OK, style {run['architecture']['style']}")
        except StepError as exc:
            stats["failed"] += 1
            log(f"{name}: {exc.step} failed: {exc}")
            _append_failure(plan, runs_dir, c, exc)
            if _is_quota_error(exc):
                if exc.step.startswith("Evaluation"):
                    log("The JUDGE hit a rate limit / quota: stopping. Run the plan again later "
                        "(done cells are kept) or change the judge.")
                    stats["stopped"] = True
                    break
                exhausted.add(label(g))
                log(f"{label(g)} hit a rate limit / quota: skipping its remaining cells for now.")
        if plan["pause_seconds"] and n < len(todo):
            time.sleep(plan["pause_seconds"])
    return stats


def _append_failure(plan, runs_dir, c, exc):
    out = batch_dir(plan, runs_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "failures.log").open("a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{label(c['generator'])}\t{c['scenario_id']}\t"
                f"repeat {c['repeat']}\t{exc.step}\t{str(exc)[:300]}\n")


# ----------------------------------------------------------------------------
# Tables for the analysis
# ----------------------------------------------------------------------------
def batch_dir(plan: dict, runs_dir: Path = RUNS_DIR) -> Path:
    return runs_dir / "batch" / plan["name"]


def batch_runs(plan_name: str, runs_dir: Path = RUNS_DIR) -> list[dict]:
    return [r for r in load_runs(runs_dir) if (r.get("batch") or {}).get("name") == plan_name]


def _words(text: str) -> int:
    return len((text or "").split())


def run_row(run: dict, weights: dict) -> dict:
    """One row per run with every measure the thesis needs."""
    s, arch, ev = run["settings"], run["architecture"], run["evaluation"]
    sc = scores_by_attribute(ev["judge"])
    cov = coverage(numbered(run["requirements"])["all_ids"], arch)
    decisions = arch["decisions"]
    usage = (run.get("generation_stats") or {}).get("usage") or {}
    row = {
        "batch": (run.get("batch") or {}).get("name", ""),
        "run_id": run["run_id"], "created_at": run["created_at"],
        "generator": f"{s['provider']}/{s['model']}",
        "judge": f"{s.get('judge_provider', s['provider'])}/{s['judge_model']}",
        "self_judged": (s["provider"], s["model"]) == (s.get("judge_provider"), s["judge_model"]),
        "scenario": run["requirements"]["scenario_id"],
        "complexity": run["requirements"].get("complexity_level", ""),
        "repeat": (run.get("batch") or {}).get("repeat"),
        "temperature": s["temperature"], "temperature_applied": s.get("temperature_applied", True),
        "style": arch["style"], "architecture": arch["name"],
        "weighted_score": weighted_score(sc, weights),
        **{a: sc[a] for a in ATTRIBUTES},
        # completeness
        "coverage_pct": cov["percent"], "missing_reqs": len(cov["missing"]),
        "invented_ids": len(cov["unknown_refs"]),
        "n_components": len(arch["components"]), "n_decisions": len(decisions),
        "n_assumptions": len(arch["assumptions"]), "n_risks": len(arch["main_risks"]),
        "n_rejected_options": len(arch["rejected_options"]),
        # justification proxies (text length only, not quality: rate a sample by hand)
        "share_decisions_with_tradeoffs": round(
            sum(_words(d["trade_offs"]) >= 3 for d in decisions) / len(decisions), 2),
        "avg_rationale_words": round(statistics.mean(_words(d["rationale"]) for d in decisions), 1),
        "avg_tradeoff_words": round(statistics.mean(_words(d["trade_offs"]) for d in decisions), 1),
        "decision_categories": ";".join(sorted({d["category"] for d in decisions})),
        "gen_seconds": (run.get("generation_stats") or {}).get("seconds"),
        "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
    }
    if run.get("baseline"):
        bsc = scores_by_attribute(run["baseline"]["judge"])
        row["baseline_weighted_score"] = weighted_score(bsc, weights)
        row.update({f"baseline_{a}": bsc[a] for a in ATTRIBUTES})
        row["structured_minus_baseline"] = round(row["weighted_score"] - row["baseline_weighted_score"], 2)
    return row


def _pairwise_agreement(values: list) -> float | None:
    pairs = list(itertools.combinations(values, 2))
    return round(sum(a == b for a, b in pairs) / len(pairs), 2) if pairs else None


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def summary_table(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per (generator, scenario): consistency and average quality across repeats."""
    out = []
    for (gen, scen), g in rows.groupby(["generator", "scenario"], sort=True):
        styles = g["style"].tolist()
        cats = [set(c.split(";")) for c in g["decision_categories"]]
        cat_j = [_jaccard(x, y) for x, y in itertools.combinations(cats, 2)]
        rec = {"generator": gen, "scenario": scen, "runs": len(g),
               "modal_style": Counter(styles).most_common(1)[0][0],
               "style_agreement": _pairwise_agreement(styles),
               "styles_seen": ", ".join(f"{k} x{v}" for k, v in Counter(styles).most_common()),
               "category_jaccard": round(statistics.mean(cat_j), 2) if cat_j else None,
               "weighted_score_mean": round(g["weighted_score"].mean(), 2),
               "weighted_score_sd": round(g["weighted_score"].std(ddof=1), 2) if len(g) > 1 else None,
               "coverage_pct_mean": round(g["coverage_pct"].mean(), 1),
               "invented_ids_total": int(g["invented_ids"].sum()),
               "assumptions_mean": round(g["n_assumptions"].mean(), 1),
               "tradeoff_share_mean": round(g["share_decisions_with_tradeoffs"].mean(), 2)}
        rec.update({f"{a}_mean": round(g[a].mean(), 2) for a in ATTRIBUTES})
        if "structured_minus_baseline" in g and g["structured_minus_baseline"].notna().any():
            rec["structured_minus_baseline_mean"] = round(g["structured_minus_baseline"].mean(), 2)
        out.append(rec)
    return pd.DataFrame(out)


def sensitivity_pivot(summary: pd.DataFrame, scenario_order: list[str]) -> pd.DataFrame:
    """generator x scenario -> modal style (mean weighted score)."""
    if summary.empty:
        return summary
    cell = summary.assign(value=summary["modal_style"] + " (" +
                          summary["weighted_score_mean"].astype(str) + ")")
    piv = cell.pivot(index="generator", columns="scenario", values="value")
    cols = [s for s in scenario_order if s in piv.columns] + [s for s in piv.columns if s not in scenario_order]
    return piv[cols]


def export_tables(plan: dict, runs_dir: Path = RUNS_DIR) -> dict:
    """Write runs.csv, summary.csv, sensitivity.csv into runs/batch/<name>/."""
    runs = batch_runs(plan["name"], runs_dir)
    out = batch_dir(plan, runs_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not runs:
        return {}
    rows = pd.DataFrame([run_row(r, plan["weights"]) for r in runs]).sort_values(
        ["generator", "scenario", "repeat"])
    summary = summary_table(rows)
    order = [scenario_requirements(s, plan["_dir"])["scenario_id"] for s in plan["scenarios"]]
    sens = sensitivity_pivot(summary, order)
    paths = {"runs": out / "runs.csv", "summary": out / "summary.csv",
             "sensitivity": out / "sensitivity.csv"}
    # utf-8-sig so Excel opens the files with the right encoding
    rows.to_csv(paths["runs"], index=False, encoding="utf-8-sig")
    summary.to_csv(paths["summary"], index=False, encoding="utf-8-sig")
    sens.to_csv(paths["sensitivity"], encoding="utf-8-sig")
    return paths
