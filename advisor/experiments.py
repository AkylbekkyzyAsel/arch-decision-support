"""Experiment helpers: consistency across repeated runs, history, and sensitivity to
requirement changes (how a model's recommendation changes between scenarios)."""
import itertools
from collections import Counter

import pandas as pd

from .evaluator import coverage, scores_by_attribute, weighted_score
from .schema import ATTRIBUTES


def requirements_from_example(example: dict) -> dict:
    """Build a saved-requirements dict from an entry of examples.EXAMPLES."""
    return {"scenario_id": example["id"], "scenario_label": example["label"],
            "complexity_level": example["complexity_level"], "is_modified_from_template": False,
            "system_name": example["system_name"], "description": example["description"],
            "functional_requirements": list(example["functional_requirements"]),
            "non_functional_requirements": list(example["non_functional_requirements"])}


# ----------------------------------------------------------------------------
# Consistency: same input, several generations
# ----------------------------------------------------------------------------
def consistency_report(archs: list[dict], all_ids: list[str]) -> dict:
    """How stable is the recommended architecture style across repeated runs?"""
    styles = [a["style"] for a in archs]
    pairs = list(itertools.combinations(range(len(styles)), 2))
    agreement = (sum(styles[i] == styles[j] for i, j in pairs) / len(pairs)) if pairs else None
    freq = Counter(styles)
    return {"runs": len(archs),
            "style_agreement": round(agreement, 2) if agreement is not None else None,
            "style_frequency": {s: round(c / len(archs), 2) for s, c in freq.most_common()},
            "per_run": [{"run": k, "style": a["style"],
                         "coverage %": coverage(all_ids, a)["percent"],
                         "decisions": len(a["decisions"]),
                         "assumptions": len(a["assumptions"])}
                        for k, a in enumerate(archs, 1)]}


# ----------------------------------------------------------------------------
# History
# ----------------------------------------------------------------------------
def current_runs(runs: list[dict]) -> list[dict]:
    """Only runs in the current single-architecture format (older files are ignored)."""
    return [r for r in runs if r.get("schema_version") == 2]


def model_label(run: dict) -> str:
    s = run["settings"]
    return "DEMO (synthetic)" if run.get("demo_mode") else f"{s['provider']}/{s['model']}"


def judge_label(run: dict) -> str:
    s = run["settings"]
    return f"{s.get('judge_provider', s['provider'])}/{s['judge_model']}"


def run_summary_row(run: dict, weights: dict) -> dict:
    ev = run["evaluation"]
    sc = scores_by_attribute(ev["judge"])
    row = {"run": run["run_id"],
           "scenario": run["requirements"].get("scenario_id", ""),
           "complexity": run["requirements"].get("complexity_level", ""),
           "model": model_label(run),
           "judge": judge_label(run),
           "style": run["architecture"]["style"],
           "weighted score": weighted_score(sc, weights),
           "coverage %": ev["coverage"]["percent"]}
    row.update({a: sc[a] for a in ATTRIBUTES})
    return row


def history_dataframe(runs: list[dict], weights: dict) -> pd.DataFrame:
    return pd.DataFrame([run_summary_row(r, weights) for r in current_runs(runs)])


# ----------------------------------------------------------------------------
# Sensitivity to requirement changes
# ----------------------------------------------------------------------------
def _model_key(run: dict) -> tuple:
    s = run["settings"]
    return (model_label(run), judge_label(run))


def sensitivity_table(runs: list[dict], weights: dict, scenario_order: list[str]) -> pd.DataFrame:
    """One row per (model, scenario) using the latest run of each. The first scenario
    (in `scenario_order`) of a model is its baseline; the delta columns show how the
    recommendation and its scores changed when the requirements changed."""
    latest = {}
    for r in sorted(current_runs(runs), key=lambda r: r["created_at"]):
        latest[(_model_key(r), r["requirements"]["scenario_id"])] = r
    order = {sid: i for i, sid in enumerate(scenario_order)}
    rows = []
    for mk in sorted({k[0] for k in latest}):
        mruns = sorted((r for (k, _), r in latest.items() if k == mk),
                       key=lambda r: order.get(r["requirements"]["scenario_id"], 999))
        base_sc = base_ws = base_style = None
        for r in mruns:
            sc = scores_by_attribute(r["evaluation"]["judge"])
            ws = weighted_score(sc, weights)
            row = {"model": mk[0], "judge": mk[1],
                   "scenario": r["requirements"]["scenario_id"],
                   "style": r["architecture"]["style"],
                   "weighted score": ws,
                   "coverage %": r["evaluation"]["coverage"]["percent"]}
            if base_sc is None:
                base_sc, base_ws, base_style = sc, ws, r["architecture"]["style"]
                row.update({"style changed vs baseline": "(baseline)", "Δ score": None})
                row.update({f"Δ {a}": None for a in ATTRIBUTES})
            else:
                row["style changed vs baseline"] = "yes" if r["architecture"]["style"] != base_style else "no"
                row["Δ score"] = round(ws - base_ws, 2)
                row.update({f"Δ {a}": sc[a] - base_sc[a] for a in ATTRIBUTES})
            rows.append(row)
    return pd.DataFrame(rows)


def _decisions_by_category(arch: dict) -> dict:
    out = {}
    for d in arch["decisions"]:
        out.setdefault(d["category"], []).append(d["choice"])
    return {k: "; ".join(v) for k, v in out.items()}


def decision_diff(base_arch: dict, changed_arch: dict) -> pd.DataFrame:
    """Side-by-side decisions per category. 'same wording' compares text only: two
    differently worded decisions can still mean the same thing, so read both columns."""
    a, b = _decisions_by_category(base_arch), _decisions_by_category(changed_arch)
    rows = []
    for cat in sorted(set(a) | set(b)):
        x, y = a.get(cat, "—"), b.get(cat, "—")
        rows.append({"category": cat, "baseline": x, "after change": y,
                     "same wording": "yes" if x.strip().lower() == y.strip().lower() else "no"})
    return pd.DataFrame(rows)
