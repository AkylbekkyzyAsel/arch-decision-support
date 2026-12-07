"""Run a batch experiment plan and export CSV tables for the thesis analysis.

    py run_experiments.py experiments/demo_check.json            # free, no API: test the setup
    py run_experiments.py experiments/pilot_free.json --dry-run  # what would run, how many requests
    py run_experiments.py experiments/pilot_free.json            # run (again later = resume)
    py run_experiments.py experiments/pilot_free.json --max 4    # only the next 4 cells
    py run_experiments.py experiments/pilot_free.json --export   # only rebuild the CSV tables

Results: every run in runs/ (visible in the app), tables in runs/batch/<plan name>/:
  runs.csv         one row per run (scores, coverage, style, justification proxies, tokens, time)
  summary.csv      one row per model x scenario (consistency across repeats, means, SD)
  sensitivity.csv  model x scenario -> recommended style (mean weighted score)
  failures.log     failed cells with the error
"""
import argparse
import sys

from advisor.batch import cells, done_keys, export_tables, label, load_plan, requests_per_cell, run_plan
from advisor.config import key_from_env, load_local_keys
from advisor.providers import PROVIDERS
from advisor.storage import load_runs


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Run a batch experiment plan")
    p.add_argument("plan", help="path to a plan JSON file (see experiments/)")
    p.add_argument("--dry-run", action="store_true", help="show what would run, make no requests")
    p.add_argument("--max", type=int, help="run at most this many cells now")
    p.add_argument("--export", action="store_true", help="only rebuild the CSV tables")
    a = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles may not be UTF-8
        sys.stdout.reconfigure(errors="replace")
    load_local_keys()
    try:
        plan = load_plan(a.plan)
    except (ValueError, OSError) as exc:
        print(exc)
        return 2

    judge = plan["judge"]
    print(f"Judge: {label(judge)}")
    for g in plan["generators"]:
        if (g["provider"], g["model"]) == (judge["provider"], judge["model"]):
            print(f"  note: {label(g)} is also the judge (self-evaluation can inflate its scores)")
    missing = sorted({g["provider"] for g in plan["generators"] + [judge]
                      if PROVIDERS[g["provider"]]["needs_key"]
                      and not key_from_env(PROVIDERS[g["provider"]]["env_vars"])})
    if missing and not a.export:
        print("Missing API keys for: " + ", ".join(missing) + " (add them to the `keys` file).")
        if not a.dry_run:
            return 2

    if a.dry_run:
        all_cells = cells(plan)
        done = done_keys(plan, load_runs())
        todo = [c for c in all_cells if (label(c["generator"]), c["scenario_id"], c["repeat"]) not in done]
        print(f"{len(all_cells)} cells ({len(plan['generators'])} generators x {len(plan['scenarios'])} "
              f"scenarios x {plan['repeats']} repeats), {len(all_cells) - len(todo)} done, "
              f"{len(todo)} to run = ~{len(todo) * requests_per_cell(plan)} requests")
        for g in plan["generators"]:
            n = sum(c["generator"] == g for c in todo)
            extra = 2 if plan["baseline"] else 1
            print(f"  {label(g)}: {n} cells, {n * extra} generator requests")
        print(f"  judge {label(judge)}: {len(todo) * (2 if plan['baseline'] else 1)} requests")
        return 0

    if not a.export:
        stats = run_plan(plan, max_cells=a.max)
        print(f"Done: {stats['done']} ok, {stats['failed']} failed, {stats['skipped']} skipped"
              + (" (stopped: judge quota)" if stats["stopped"] else ""))
    paths = export_tables(plan)
    if paths:
        print("Tables:")
        for k, v in paths.items():
            print(f"  {k}: {v}")
    else:
        print("No runs for this plan yet.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
