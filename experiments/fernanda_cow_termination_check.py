"""
experiments/fernanda_cow_termination_check.py

Termination-status verification for the three Phase 2 COW baseline runs
(experiments/fernanda_cow_baselines.py). Run.py never checks solver
termination status -- that gap is the reason every *_termination_*.py
script in this folder exists -- so these three brand-new single-window
solves get the same check before being trusted, rather than assumed
optimal because their outputs happened to match the acceptance targets.

Read-only. Does not modify Run.py, functions_params.py, clean_data.py, or
scenarios.json, and does not write any Output/ file (the real runs already
did that in fernanda_cow_baselines.py; this only re-solves in memory to
check termination status and discard the model).

ASSUMPTIONS FLAGGED
Reuses build_all_constraints() and CONSTRAINT_BUILD_ORDER from
experiments/branch_validation_termination_diagnostic.py rather than
duplicating them, since foresight=decision_period=70 here produces exactly
one window (2030-2100, confirmed in fernanda_cow_baselines.py's own
ASSUMPTIONS FLAGGED item 1), so no rolling-horizon loop is needed, only
that one module's single-window model-building helper.

Run from the repo root: python -m experiments.fernanda_cow_termination_check
"""

import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pyomo.environ as pyo

from clean_data import process_scenario_data
from functions_params import make_functions, Params
from experiments.branch_validation_termination_diagnostic import build_all_constraints
from experiments.fernanda_cow_baselines import (
    TECHNOLOGIES, STORAGE_BASED_TECHNOLOGIES, DISCOUNT_RATE, PENALTY_CDR,
    PENALTY_STORAGE, FORESIGHT, DECISION_PERIOD, MAX_GROWTH_RATE, MIN_DECLINE_RATE,
    RUNS, SCENARIO_KEY,
)

OUT_DIR = "Output/Cow"


def check_one(run_id, file_path, scenario):
    df = process_scenario_data(file_path, scenario)
    years = sorted(df["Year"].tolist())
    start_year, end_year = min(years), max(years)

    params = Params(
        dataframe=df, years=years, foresight=FORESIGHT, decision_period=DECISION_PERIOD,
        discount_rate=DISCOUNT_RATE, max_growth_rate=MAX_GROWTH_RATE, min_decline_rate=MIN_DECLINE_RATE,
        penalty_cdr=PENALTY_CDR, penalty_storage=PENALTY_STORAGE, technologies=TECHNOLOGIES,
        storage_based_technologies=STORAGE_BASED_TECHNOLOGIES, previous_decision={i: {} for i in TECHNOLOGIES},
    )

    model = pyo.ConcreteModel()
    model.I = pyo.Set(initialize=TECHNOLOGIES)
    model.T = pyo.Set(initialize=range(start_year, end_year + 1))
    model.x = pyo.Var(model.I, model.T, domain=pyo.NonNegativeReals)
    model.excess_storage = pyo.Var(model.T, domain=pyo.NonNegativeReals)
    model.unmet_cdr = pyo.Var(model.T, domain=pyo.NonNegativeReals)
    model.growth_active = pyo.Var(model.I, model.T, domain=pyo.Binary)
    model.is_deployed = pyo.Var(model.I, model.T, domain=pyo.Binary)

    fns = make_functions(params)
    model.obj = pyo.Objective(rule=fns["total_cost"], sense=pyo.minimize)
    build_all_constraints(model, fns)

    solver = pyo.SolverFactory("gurobi", solver_io="python")
    log_path = f"{OUT_DIR}/{run_id}_termination_check_gurobi.log"
    if os.path.exists(log_path):
        os.remove(log_path)
    solver.options["LogFile"] = log_path
    solver.options["MIPGap"] = 1e-4
    solver.options["IterationLimit"] = 200000
    solver.options["OptimalityTol"] = 1e-8

    result = solver.solve(model)
    term_cond = result.solver.termination_condition
    gurobi_model = solver._solver_model
    try:
        gap = gurobi_model.MIPGap
    except Exception:
        gap = None

    return term_cond, gap


def main():
    with open("scenarios.json", "r") as f:
        scenarios = json.load(f)
    scenario = scenarios[SCENARIO_KEY]

    results = []
    for cfg in RUNS:
        print(f"Checking {cfg['run_id']} ({cfg['file_path']})...")
        term_cond, gap = check_one(cfg["run_id"], cfg["file_path"], scenario)
        ok = term_cond == pyo.TerminationCondition.optimal
        results.append((cfg["run_id"], term_cond, gap, ok))
        print(f"  termination={term_cond}  gap={gap}  {'PASS' if ok else 'FAIL'}")
        if not ok:
            raise AssertionError(f"{cfg['run_id']} did not terminate OPTIMAL: {term_cond}, gap={gap}")

    print("\nAll three COW baseline runs confirmed OPTIMAL termination.")
    for run_id, term_cond, gap, ok in results:
        print(f"  {run_id:<20} {str(term_cond):<10} gap={gap}")


if __name__ == "__main__":
    main()
