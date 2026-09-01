"""
experiments/fernanda_shock_termination_check.py

Termination-status verification for the 8 Phase 3 shock runs
(experiments/fernanda_shock_representative.py). Run.py never checks
solver termination status -- the reason every *_termination_*.py script
in this folder exists -- so these 8 new multi-window rolling/blind solves
against previously-unrun input files (Input_mod_high.xlsx,
Input_mod_low.xlsx) get the same check before being trusted.

Read-only. Does not modify Run.py, functions_params.py, clean_data.py, or
scenarios.json, and does not write any Output/ file (the real runs
already did that in fernanda_shock_representative.py; this only re-solves
in memory, window by window, to check termination and discard the model).

ASSUMPTIONS FLAGGED
Reuses build_all_constraints() from
experiments/branch_validation_termination_diagnostic.py rather than
duplicating it. Unlike Phase 2's COW runs (single window each), these are
genuine multi-window rolling-horizon solves (F25D10: 7 windows: F10D25: 3
windows, matching the certified BranchValidation counts exactly, since
window count depends only on F/D/horizon, not on which input file is
loaded), so this script's main loop replicates Run.py's window-stepping
logic (window bounds, commit_year) rather than solving just one window
as Phase 2's check did.

Run from the repo root: python -m experiments.fernanda_shock_termination_check
"""

import os
import sys
import json
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pyomo.environ as pyo

from clean_data import process_scenario_data
from functions_params import make_functions, Params
from experiments.branch_validation_termination_diagnostic import build_all_constraints
from experiments.fernanda_shock_representative import (
    TECHNOLOGIES, STORAGE_BASED_TECHNOLOGIES, DISCOUNT_RATE, PENALTY_CDR,
    PENALTY_STORAGE, RUNS,
)


def check_one(cfg, scenario):
    """Re-solve every window of one config, in memory, checking termination
    status per window. Mirrors Run.py's own window/commit_year arithmetic
    (see Run.py's main loop) closely enough to hit the same windows, but
    does not extrapolate gap years or write any output -- termination
    status is independent of both."""
    df = process_scenario_data(cfg["file_path"], scenario)
    years = sorted(df["Year"].tolist())
    foresight, decision_period = cfg["foresight"], cfg["decision_period"]

    previous_decision = {i: {} for i in TECHNOLOGIES}
    solver = pyo.SolverFactory("gurobi", solver_io="python")
    start_years = list(range(min(years), max(years) + 1, decision_period))
    window_results = []

    for start_year in start_years:
        end_year = min(start_year + foresight - 1, max(years))
        if end_year == 2099:
            end_year = 2100
        if end_year == start_year:
            continue

        params = Params(
            dataframe=df, years=years, foresight=foresight, decision_period=decision_period,
            discount_rate=DISCOUNT_RATE, max_growth_rate=cfg["max_growth_rate"],
            min_decline_rate=cfg["min_decline_rate"], penalty_cdr=PENALTY_CDR,
            penalty_storage=PENALTY_STORAGE, technologies=TECHNOLOGIES,
            storage_based_technologies=STORAGE_BASED_TECHNOLOGIES, previous_decision=previous_decision,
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

        # No LogFile set: this is a lightweight in-memory check, not the
        # real run, so no per-window log file is written.
        solver.options["MIPGap"] = 1e-4
        solver.options["IterationLimit"] = 200000
        solver.options["OptimalityTol"] = 1e-8

        t0 = time.monotonic()
        result = solver.solve(model)
        solve_seconds = time.monotonic() - t0
        term_cond = result.solver.termination_condition
        gurobi_model = solver._solver_model
        try:
            gap = gurobi_model.MIPGap
        except Exception:
            gap = None

        window_results.append({
            "window": f"{start_year}-{end_year}", "termination": str(term_cond),
            "gap": gap, "seconds": round(solve_seconds, 3),
        })

        if term_cond != pyo.TerminationCondition.optimal:
            return window_results, False

        # Commit years forward exactly as Run.py does, so later windows see
        # the same previous_decision this config's real run would have.
        if decision_period > foresight:
            commit_year = end_year + 1
        else:
            commit_year = start_year + decision_period + 1 if start_year + decision_period >= 2100 else start_year + decision_period
        for i in TECHNOLOGIES:
            for t in model.T:
                if start_year <= t < commit_year:
                    previous_decision[i][t] = max(0, pyo.value(model.x[i, t]))

    return window_results, True


def main():
    with open("scenarios.json", "r") as f:
        scenarios = json.load(f)
    scenario = scenarios["mod"]

    all_ok = True
    for cfg in RUNS:
        print(f"\nChecking {cfg['run_id']}...")
        window_results, ok = check_one(cfg, scenario)
        for w in window_results:
            flag = "" if w["termination"] == "optimal" else "  <-- NOT OPTIMAL"
            print(f"  {w['window']:<12} termination={w['termination']:<10} gap={w['gap']}  ({w['seconds']}s){flag}")
        print(f"  {'PASS' if ok else 'FAIL'}: {len(window_results)} windows checked")
        all_ok &= ok

    print()
    if all_ok:
        print("All 8 Phase 3 runs: every window terminated OPTIMAL.")
    else:
        raise AssertionError("At least one window did not terminate OPTIMAL -- see above, stop and report per the execution plan's stop-and-ask list.")


if __name__ == "__main__":
    main()
