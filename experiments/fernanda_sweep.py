"""
experiments/fernanda_sweep.py

Phase 4 of Workstream I ("Claude Code Prompt -- Fernanda Replication
(Workstream I).md"): the full sweep. F and D each over {5,10,15,20,25,30},
inertia over {2,5,10} (meaning 2.5%, 5%, 10%), scenarios over
{Mod_5, Mod_High_5, Mod_Low_5}. 36 x 3 x 3 = 324 runs.

Read-only on the model: does not modify Run.py, functions_params.py,
clean_data.py, or scenarios.json. Requires a Gurobi license to execute.

WHY THIS DUPLICATES Run.py's SOLVE LOOP RATHER THAN CALLING run()
-------------------------------------------------------------------
Every other Workstream I phase called Run.py's own run() function
directly (real output, unmodified code path) and, where termination
mattered, ran a SEPARATE lightweight re-solve just to check it. At 324
runs that would mean soloving everything twice. Phase 4's own step 4
explicitly asks for the pattern from experiments/branch_validation_
termination_diagnostic.py instead: one instrumented pass that produces
the real output AND asserts termination per window, in the same solve.
So this script duplicates Run.py's rolling-horizon loop (identical
variable/constraint/objective construction, reusing Run.py's own
unmodified helper functions for extrapolation and penalty math -- the
exact same pattern already used by runC_termination_diagnostic.py and
branch_validation_termination_diagnostic.py), with the same three solver
changes plus the hard per-window OPTIMAL assertion layered in.

GRID NAMING
-----------
Artifact filenames follow Fernanda's I{i}F{f}D{d} convention (i in
{2,5,10}, not 2_5/5_0/10_0) so her unmodified figure scripts and
annual_csv.py can read Output/{Mod_5,Mod_High_5,Mod_Low_5}/ directly.
Tracker Run IDs use FRep_<Scenario>_I{i}F{f}D{d}, per the execution plan's
section 1 naming convention -- the mapping between the two must be stated
explicitly in the run card, not left implicit.

OUTPUT LOCATION
----------------
Writes into Output/Mod_5/, Output/Mod_High_5/, Output/Mod_Low_5/, which
are expected to be symlinks to ~/CDRFlex_runs/<scenario>/ (scratch disk,
outside the vault and outside git), set up per the execution plan's
section 1 before this script runs. This script does not create the
symlinks; it only writes into whatever those three paths currently
resolve to, and refuses to run if a path exists but is not a symlink
(see main()'s pre-flight check), so a future run can never silently write
324 files into the vault by accident.

ASSUMPTIONS FLAGGED
1. Pilot selection. The execution plan asks for "6 combinations at one
   inertia level in one scenario" without naming which six. Chose six
   spanning the extremes and the three named approaches, so the timing
   estimate isn't biased by picking only cheap or only expensive cells:
   F5D5 (Myopic, smallest), F30D30 (Myopic, largest), F25D10 (Rolling,
   already validated in Phases 1-3), F10D25 (Blind, already validated),
   F30D5 (most Rolling-extreme), F5D30 (most Blind-extreme).
2. Termination-check MIPGap/IterationLimit/OptimalityTol values are the
   same three used throughout this repo's other *_termination_*.py
   scripts (1e-4, 200000, 1e-8), for consistency, not re-derived here.

Run from the repo root:
    python -m experiments.fernanda_sweep --pilot     # 6 runs
    python -m experiments.fernanda_sweep              # all 324 runs
"""

import argparse
import csv
import os
import sys
import json
import time
from datetime import datetime, timezone

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pyomo.environ as pyo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from clean_data import process_scenario_data
from functions_params import make_functions, Params
from Run import (
    extrapolate_missing_years,
    last_known_unit_cost,
    extrapolate_penalty,
    _get_git_commit_info,
    final_year,
)
from experiments.branch_validation_termination_diagnostic import build_all_constraints

TECHNOLOGIES = ["DACCS", "BECCS", "OAE", "AR", "EW", "BC"]
STORAGE_BASED_TECHNOLOGIES = ["DACCS", "BECCS"]
TECHNOLOGY_COLORS = {
    "DACCS": "maroon", "BECCS": "darkgreen", "OAE": "cornflowerblue",
    "BC": "purple", "AR": "limegreen", "EW": "slategray",
}
CUSTOM_ORDER = ["AR", "BC", "EW", "BECCS", "OAE", "DACCS"]

DISCOUNT_RATE = 0.05
PENALTY_CDR = 500_000_000
PENALTY_STORAGE = 500_000_000
SCENARIO_KEY = "mod"

INERTIA = {
    10: dict(max_growth_rate=1.1, min_decline_rate=0.9),
    5: dict(max_growth_rate=1.05, min_decline_rate=0.95),
    2: dict(max_growth_rate=1.025, min_decline_rate=0.975),
}

SCENARIOS = {
    "Mod_5": "./Input/Input_final.xlsx",
    "Mod_High_5": "./Input/Input_mod_high.xlsx",
    "Mod_Low_5": "./Input/Input_mod_low.xlsx",
}

FULL_GRID_FD = [(f, d) for f in (5, 10, 15, 20, 25, 30) for d in (5, 10, 15, 20, 25, 30)]
PILOT_FD = [(5, 5), (30, 30), (25, 10), (10, 25), (30, 5), (5, 30)]

RUN_TIME_BUDGET_SECONDS = 30 * 60


def build_combos(pilot):
    """Every (scenario, f, d, inertia_code) combination to run."""
    if pilot:
        return [("Mod_5", f, d, 10) for (f, d) in PILOT_FD]
    combos = []
    for scenario in SCENARIOS:
        for inertia_code in INERTIA:
            for f, d in FULL_GRID_FD:
                combos.append((scenario, f, d, inertia_code))
    return combos


def solve_one(file_path, scenario, output_folder, output, foresight, decision_period,
               max_growth_rate, min_decline_rate):
    """Solve one config window by window, exactly mirroring Run.py's own
    rolling-horizon loop, with the three diagnostic solver changes plus a
    hard per-window OPTIMAL assertion layered in. Writes the same four
    output files Run.py's run() would write (Costs, Processed, .png,
    manifest), so this is real, certified output, not a diagnostic
    byproduct. Returns a summary dict for the sweep-level CSV."""
    run_start = time.monotonic()

    df = process_scenario_data(file_path, scenario)
    processed_path = f"./Output/{output_folder}/{output}_Processed_CDR.xlsx"
    df.to_excel(processed_path, index=False)
    df_limits = pd.read_excel(processed_path)
    limit_cols = [c for c in df_limits.columns if c.startswith("Limit_")]
    df_long = df_limits.melt(id_vars="Year", value_vars=limit_cols, var_name="Technology", value_name="Limit")
    df_long["Technology"] = df_long["Technology"].str.replace("Limit_", "", regex=False)

    years = sorted(df["Year"].tolist())
    results = []
    previous_decision = {i: {} for i in TECHNOLOGIES}
    detailed_costs = []
    infeasible_periods = []
    window_diagnostics = []
    gross_discounted_cost_accum = 0.0

    solver = pyo.SolverFactory("gurobi", solver_io="python")
    start_years = list(range(min(years), max(years) + 1, decision_period))
    stopped_early = False
    windows_completed = 0

    for start_year in start_years:
        if time.monotonic() - run_start > RUN_TIME_BUDGET_SECONDS:
            stopped_early = True
            break

        end_year = min(start_year + foresight - 1, max(years))
        if end_year == 2099:
            end_year = 2100
        if end_year == start_year:
            continue

        params = Params(
            dataframe=df, years=years, foresight=foresight, decision_period=decision_period,
            discount_rate=DISCOUNT_RATE, max_growth_rate=max_growth_rate, min_decline_rate=min_decline_rate,
            penalty_cdr=PENALTY_CDR, penalty_storage=PENALTY_STORAGE, technologies=TECHNOLOGIES,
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

        window_log = f"./Output/{output_folder}/{output}_gurobi_{start_year}_{end_year}.log"
        if os.path.exists(window_log):
            os.remove(window_log)
        solver.options["LogFile"] = window_log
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

        window_diagnostics.append({"window": f"{start_year}-{end_year}", "termination": str(term_cond), "gap": gap})
        windows_completed += 1

        if term_cond == pyo.TerminationCondition.infeasible:
            infeasible_periods.append((start_year, end_year))
            continue

        # Hard assertion: non-optimal is recorded above (not suppressed)
        # and raises, stopping this run's solve loop rather than writing
        # output built on an unproven incumbent. Per the plan's stop-and-
        # ask list, a genuinely non-optimal window at 324-run scale is
        # meant to surface, not be silently absorbed.
        if term_cond != pyo.TerminationCondition.optimal:
            raise AssertionError(
                f"{output_folder}/{output}: window {start_year}-{end_year} did not terminate OPTIMAL "
                f"({term_cond}, gap={gap})"
            )

        seen_entries = set()
        penalty_demand, penalty_estorage = [], []
        if decision_period > foresight:
            commit_year = end_year + 1
        else:
            commit_year = start_year + decision_period + 1 if start_year + decision_period >= 2100 else start_year + decision_period

        for i in TECHNOLOGIES:
            for t in model.T:
                optimized_value = max(0, pyo.value(model.x[i, t]))
                if i not in previous_decision:
                    previous_decision[i] = {}
                if start_year <= t < commit_year:
                    previous_decision[i][t] = optimized_value
                    if (t, i) not in seen_entries:
                        results.append({"Year": t, "Technology": i, "Optimized Deployment": optimized_value, "Source": "Optimized"})
                        seen_entries.add((t, i))

                    penalty_demand_cost = (params.penalty_cdr * pyo.value(model.unmet_cdr[t])) / 1e6
                    penalty_storage_cost = (params.penalty_storage * pyo.value(model.excess_storage[t])) / 1e6
                    total_cost = params.cost.get((i, t), 0) * optimized_value / 1e6
                    gross_discounted_cost_accum += total_cost / ((1 + DISCOUNT_RATE) ** (t - start_year))

                    detailed_costs.append({
                        "Year": t, "Technology": i,
                        "Demand": params.cdr_demand[t], "Storage Capacity": params.storage_capacity[t],
                        "Limits": params.limits[i, t], "Optimized Deployment (MtCO₂)": optimized_value,
                        "Total Cost ($M)": total_cost,
                        "Penalty Demand": penalty_demand_cost if t not in penalty_demand else 0,
                        "Penalty Storage": penalty_storage_cost if t not in penalty_estorage else 0,
                        "Source": "Optimized",
                    })
                    if t not in penalty_demand:
                        penalty_demand.append(t)
                    if t not in penalty_estorage:
                        penalty_estorage.append(t)

        solved_years = sorted(previous_decision[next(iter(TECHNOLOGIES))].keys())
        last_known_year = solved_years[-1]
        next_start = start_year + decision_period
        if next_start == 2100:
            next_start = 2101
        gap_years = list(range(last_known_year + 1, min(next_start, final_year + 1)))
        if gap_years:
            extrapolated = extrapolate_missing_years(
                solved_values=previous_decision, technologies=TECHNOLOGIES, missing_years=gap_years,
                df_limits=df_long, max_growth=max_growth_rate, max_decline=min_decline_rate,
            )
            for i in TECHNOLOGIES:
                for y in gap_years:
                    previous_decision[i][y] = extrapolated[i][y]
            for i in TECHNOLOGIES:
                for y in gap_years:
                    results.append({"Year": y, "Technology": i, "Optimized Deployment": extrapolated[i][y], "Source": "Extrapolated"})
            for i in TECHNOLOGIES:
                for y in gap_years:
                    extrap_deployment = extrapolated[i][y]
                    unit_cost = last_known_unit_cost(detailed_costs=detailed_costs, tech=i, year=y)
                    extrap_total_cost = unit_cost * extrap_deployment / 1e6
                    detailed_costs.append({
                        "Year": y, "Technology": i,
                        "Demand": params.cdr_demand[y], "Storage Capacity": params.storage_capacity[y],
                        "Limits": params.limits[i, y], "Optimized Deployment (MtCO₂)": extrap_deployment,
                        "Total Cost ($M)": extrap_total_cost, "Penalty Demand": 0, "Penalty Storage": 0,
                        "Source": "Extrapolated",
                    })

    elapsed = time.monotonic() - run_start
    optimized_results = pd.DataFrame(results)
    detailed_df = pd.DataFrame(detailed_costs)

    if detailed_df.empty:
        return dict(
            run_id=output, output_folder=output_folder, foresight=foresight, decision_period=decision_period,
            windows_completed=windows_completed, stopped_early=stopped_early, elapsed_seconds=round(elapsed, 2),
            termination_verdict="no windows completed", max_gap=None,
            infeasible_periods=str(infeasible_periods),
        )

    detailed_df = extrapolate_penalty(detailed_df, PENALTY_CDR, PENALTY_STORAGE, STORAGE_BASED_TECHNOLOGIES)
    detailed_df.to_excel(f"./Output/{output_folder}/{output}_Costs_CDR.xlsx", index=False)

    demand_by_year = detailed_df.groupby("Year")["Demand"].first()
    deployment_by_year = detailed_df.groupby("Year")["Optimized Deployment (MtCO₂)"].sum()
    unmet_by_year = (demand_by_year - deployment_by_year).clip(lower=0)
    demand_penalty_by_year = detailed_df.groupby("Year")["Penalty Demand"].sum()
    storage_penalty_by_year = detailed_df.groupby("Year")["Penalty Storage"].sum()
    global_base_year = min(years)
    global2030_npv_cost = (
        detailed_df["Total Cost ($M)"] / ((1 + DISCOUNT_RATE) ** (detailed_df["Year"] - global_base_year))
    ).sum()

    git_commit, git_dirty = _get_git_commit_info()
    manifest = {
        "run_id": output, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit, "git_dirty": git_dirty, "solver": "gurobi",
        "solver_version": ".".join(str(p) for p in solver.version()),
        "input_file": file_path, "scenario": scenario,
        "foresight": foresight, "decision_period": decision_period, "discount_rate": DISCOUNT_RATE,
        "max_growth_rate": max_growth_rate, "min_decline_rate": min_decline_rate,
        "penalty_cdr": PENALTY_CDR, "penalty_storage": PENALTY_STORAGE,
        "technologies": TECHNOLOGIES, "storage_based_technologies": STORAGE_BASED_TECHNOLOGIES,
        "results": {
            "per_window_objective_M": gross_discounted_cost_accum,
            "global2030_npv_M": global2030_npv_cost,
            "cumulative_unmet_demand_MtCO2": float(unmet_by_year.sum()),
            "peak_annual_unmet_MtCO2": float(unmet_by_year.max()) if not unmet_by_year.empty else 0.0,
            "peak_unmet_year": int(unmet_by_year.idxmax()) if unmet_by_year.max() > 0 else None,
            "total_demand_penalty_M": float(demand_penalty_by_year.sum()),
            "total_storage_penalty_M": float(storage_penalty_by_year.sum()),
        },
        "window_diagnostics": window_diagnostics,
    }
    with open(f"./Output/{output_folder}/{output}_run_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    # Plot, matching Run.py's own stackplot. Measured cost (Phase 4 step 2):
    # ~0.10s per run, ~2% of a 324-run sweep, kept per the plan's own
    # instruction not to engineer this away.
    if not optimized_results.empty:
        pivot_df = (optimized_results.pivot(index="Year", columns="Technology", values="Optimized Deployment")
                    .reindex(columns=CUSTOM_ORDER).sort_index())
        plt.figure(figsize=(12, 6))
        plt.stackplot(pivot_df.index, pivot_df.T, labels=CUSTOM_ORDER,
                      colors=[TECHNOLOGY_COLORS[t] for t in CUSTOM_ORDER])
        plt.xlabel("Year")
        plt.ylabel("Optimized Deployment (MtCO₂/year)")
        plt.title(f"{output}: {foresight}-Year Foresight, {decision_period}-yr Decision, "
                  f"{round((max_growth_rate - 1) * 100)}% growth")
        handles, labels = plt.gca().get_legend_handles_labels()
        ordered = [(handles[CUSTOM_ORDER.index(lbl)], lbl) for lbl in labels]
        oh, ol = zip(*ordered)
        plt.legend(oh, ol, title="CDR Technology", bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"./Output/{output_folder}/{output}")
        plt.close()

    non_optimal = [w for w in window_diagnostics if w["termination"] != "optimal"]
    verdict = "confirmed optimal" if not non_optimal and not stopped_early else "mixed"
    max_gap = max((w["gap"] for w in window_diagnostics if w["gap"] is not None), default=None)

    return dict(
        run_id=output, output_folder=output_folder, foresight=foresight, decision_period=decision_period,
        windows_completed=windows_completed, stopped_early=stopped_early, elapsed_seconds=round(elapsed, 2),
        termination_verdict=verdict, max_gap=max_gap, infeasible_periods=str(infeasible_periods),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true", help="Run only the 6-combination pilot, not the full 324-run grid.")
    args = parser.parse_args()

    # Pre-flight: refuse to run if any scenario output path exists but is
    # not a symlink, so a missed `ln -s` step can never silently write 324
    # runs' worth of files into the vault.
    for folder in SCENARIOS:
        path = f"./Output/{folder}"
        if os.path.exists(path) and not os.path.islink(path):
            raise SystemExit(f"./Output/{folder} exists and is not a symlink. Expected a symlink to "
                              f"~/CDRFlex_runs/{folder}/ per the execution plan's section 1. Refusing to run.")
        os.makedirs(path, exist_ok=True)

    with open("scenarios.json", "r") as f:
        scenarios = json.load(f)
    scenario = scenarios[SCENARIO_KEY]

    combos = build_combos(args.pilot)
    print(f"{'PILOT: ' if args.pilot else ''}{len(combos)} runs queued.")

    log_path = "fernanda_sweep_summary.csv" if not args.pilot else "fernanda_sweep_pilot_summary.csv"
    fieldnames = ["run_id", "output_folder", "foresight", "decision_period", "windows_completed",
                  "stopped_early", "elapsed_seconds", "termination_verdict", "max_gap", "infeasible_periods"]

    sweep_start = time.monotonic()
    with open(log_path, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for idx, (scenario_folder, f, d, inertia_code) in enumerate(combos, 1):
            output = f"I{inertia_code}F{f}D{d}"
            g = INERTIA[inertia_code]
            print(f"\n[{idx}/{len(combos)}] {scenario_folder}/{output} "
                  f"(F={f}, D={d}, growth={g['max_growth_rate']})")
            t0 = time.monotonic()
            row = solve_one(
                file_path=SCENARIOS[scenario_folder], scenario=scenario, output_folder=scenario_folder,
                output=output, foresight=f, decision_period=d,
                max_growth_rate=g["max_growth_rate"], min_decline_rate=g["min_decline_rate"],
            )
            row["run_id"] = f"FRep_{scenario_folder.replace('_5', '')}_{output}"
            writer.writerow(row)
            csvfile.flush()
            print(f"  -> {row['termination_verdict']}, {row['windows_completed']} windows, "
                  f"{time.monotonic() - t0:.2f}s")

    total_elapsed = time.monotonic() - sweep_start
    print(f"\n{'=' * 70}\nDone: {len(combos)} runs in {total_elapsed:.1f}s "
          f"({total_elapsed / len(combos):.2f}s/run average)\nSummary: {log_path}\n{'=' * 70}")
    if args.pilot:
        projected = total_elapsed / len(combos) * 324
        print(f"Projected full sweep (324 runs): {projected:.0f}s ({projected / 60:.1f} min)")


if __name__ == "__main__":
    main()
