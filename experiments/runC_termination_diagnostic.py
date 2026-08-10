"""
experiments/runC_termination_diagnostic.py

Diagnostic-only re-solve of RunC_ITC_Sunset, testing the 2026-07-22
methodology review's finding 1 ("CDR-Flex Subsidy Figures -- Methodology
Review (2026-07-22).md"): Run.py:344 sets IterationLimit = 20000 and only
ever checks for solver.TerminationCondition.infeasible, so an
iteration-limited (or otherwise suboptimal) incumbent would be accepted
silently. The recorded 82.6 MtCO2 unmet-demand result for RunC is suspected
of being an artifact of that uncaptured cap rather than a true optimum.

This script does NOT modify Run.py, functions_params.py, clean_data.py,
scenarios_high.json, or any Input/*.xlsx file. It duplicates only the
rolling-horizon solve loop (identical variable/constraint/objective
construction, reusing Run.py's own unmodified helper functions for
extrapolation, IIS handling, and manifest math) so that exactly three
diagnostic changes can be applied without touching the certified code path:

  1. Gurobi log file enabled, one per rolling window.
  2. MIPGap set explicitly to Gurobi's own default (1e-4), rather than left
     implicit (Run.py never sets it at all).
  3. IterationLimit raised 10x: 20,000 -> 200,000 (Run.py's finding-1 cap),
     instead of removed outright, to keep a runaway guard while ruling out
     the original cap as a plausible binding constraint.

Plus, per the review's explicit ask ("Rerun with solver logs, an explicit
MIPGap, and a termination-status assertion"): a hard per-window assertion
that Gurobi's termination status is OPTIMAL. Unlike Run.py -- which only
special-cases `infeasible` and silently proceeds on anything else -- a
non-optimal window here is recorded (status + final MIP gap) and printed,
never suppressed. The loop still continues past a failed assertion so every
window's status can be reported, per the diagnostic's brief.

Writes to Output/RunC_TerminationDiagnostic/, NOT Output/SubsidyTest/, so
the certified RunC_ITC_Sunset_* artifacts are untouched. Reads
Input_subsidy_sunset_fixed.xlsx (unmodified) via the same build_scenario()
override experiments/subsidy_experiment.py uses (imported, not copied).

Time-boxed: if the cumulative solve time across windows exceeds
TIME_BUDGET_SECONDS, the loop stops before starting the next window and
writes up whatever windows completed.

Run from the repo root:
    python -m experiments.runC_termination_diagnostic

CAUTION for future editors: importing experiments.subsidy_experiment is
safe (its run_all() is guarded by `if __name__ == "__main__"`), but running
*that* module itself with `-m` or as a script executes the full RunA/B/C
harness against Output/SubsidyTest/ -- do not do that by accident while
poking at this file.
"""

import os
import sys
import json
import time
from datetime import datetime, timezone

import pandas as pd
import pyomo.environ as pyo
from pyomo.core.expr.visitor import expression_to_string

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
from experiments.subsidy_experiment import (
    TECHNOLOGIES,
    STORAGE_BASED_TECHNOLOGIES,
    DISCOUNT_RATE,
    PENALTY_CDR,
    PENALTY_STORAGE,
    FORESIGHT,
    DECISION_PERIOD,
    MAX_GROWTH_RATE,
    MIN_DECLINE_RATE,
    build_scenario,
)

TIME_BUDGET_SECONDS = 30 * 60

OUTPUT_FOLDER = "RunC_TerminationDiagnostic"
RUN_NAME = "RunC_ITC_Sunset_TerminationDiagnostic"
INPUT_FILE = "./Input/Input_subsidy_sunset_fixed.xlsx"

# Certified values being tested against, read directly from the reproduced
# Output/SubsidyTest/RunC_ITC_Sunset_run_manifest.json (2026-08-10), which
# itself matches the F-Model Run Tracker card exactly (82.6 MtCO2, $205,467M).
CERTIFIED_RUNC = {
    "global2030_npv_M": 205466.88212971957,
    "cumulative_unmet_demand_MtCO2": 82.58546555325603,
    "peak_annual_unmet_MtCO2": 10.764961244292579,
    "peak_unmet_year": 2087,
    "total_demand_penalty_M": 41292.73277662769,
    "source": "Output/SubsidyTest/RunC_ITC_Sunset_run_manifest.json",
}


def main():
    os.makedirs(f"./Output/{OUTPUT_FOLDER}", exist_ok=True)

    with open("scenarios_high.json", "r") as f:
        scenarios = json.load(f)
    scenario = build_scenario("high", "Medium", scenarios, TECHNOLOGIES)

    df = process_scenario_data(INPUT_FILE, scenario)
    df.to_excel(f"./Output/{OUTPUT_FOLDER}/{RUN_NAME}_Processed_CDR.xlsx", index=False)

    df_limits = pd.read_excel(f"./Output/{OUTPUT_FOLDER}/{RUN_NAME}_Processed_CDR.xlsx")
    limit_cols = [c for c in df_limits.columns if c.startswith("Limit_")]
    df_long = df_limits.melt(id_vars="Year", value_vars=limit_cols, var_name="Technology", value_name="Limit")
    df_long["Technology"] = df_long["Technology"].str.replace("Limit_", "", regex=False)

    years = sorted(df["Year"].tolist())

    results = []
    previous_decision = {i: {} for i in TECHNOLOGIES}

    solver = pyo.SolverFactory("gurobi", solver_io="python")

    start_years = list(range(min(years), max(years) + 1, DECISION_PERIOD))
    infeasible_periods = []
    detailed_costs = []
    gross_discounted_cost_accum = 0.0

    window_diagnostics = []
    run_start = time.monotonic()
    stopped_early = False
    windows_completed = 0

    for start_year in start_years:
        elapsed = time.monotonic() - run_start
        if elapsed > TIME_BUDGET_SECONDS:
            print(
                f"\n⏱️ Time budget ({TIME_BUDGET_SECONDS}s) exceeded after "
                f"{elapsed:.0f}s -- stopping before window starting {start_year}."
            )
            stopped_early = True
            break

        end_year = min(start_year + FORESIGHT - 1, max(years))
        if end_year == 2099:
            end_year = 2100
        if end_year == start_year:
            continue

        print(f"\n\U0001f535 Optimizing for {start_year} - {end_year} \U0001f535")

        params = Params(
            dataframe=df,
            years=years,
            foresight=FORESIGHT,
            decision_period=DECISION_PERIOD,
            discount_rate=DISCOUNT_RATE,
            max_growth_rate=MAX_GROWTH_RATE,
            min_decline_rate=MIN_DECLINE_RATE,
            penalty_cdr=PENALTY_CDR,
            penalty_storage=PENALTY_STORAGE,
            technologies=TECHNOLOGIES,
            storage_based_technologies=STORAGE_BASED_TECHNOLOGIES,
            previous_decision=previous_decision,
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

        iis_mapping = {}
        gurobi_mapping = {}

        model.growth_activation_lower = pyo.ConstraintList()
        iis_mapping["growth_activation_lower"] = {}
        counter = 1
        for i in model.I:
            for t in model.T:
                expr = fns["growth_activation_lower"](model, i, t)
                if expr is not pyo.Constraint.Skip:
                    model.growth_activation_lower.add(expr=expr)
                    iis_mapping["growth_activation_lower"][counter] = (i, t)
                    gurobi_mapping[counter] = ("growth_activation_lower", (i, t))
                    counter += 1

        model.growth_activation_upper = pyo.ConstraintList()
        iis_mapping["growth_activation_upper"] = {}
        counter = 1
        for i in model.I:
            for t in model.T:
                expr = fns["growth_activation_upper"](model, i, t)
                if expr is not pyo.Constraint.Skip:
                    model.growth_activation_upper.add(expr=expr)
                    iis_mapping["growth_activation_upper"][counter] = (i, t)
                    gurobi_mapping[counter] = ("growth_activation_upper", (i, t))
                    counter += 1

        model.enforce_growth = pyo.ConstraintList()
        iis_mapping["enforce_growth"] = {}
        counter = 1
        for i in model.I:
            for t in model.T:
                expr = fns["enforce_growth"](model, i, t)
                if expr is not pyo.Constraint.Skip:
                    model.enforce_growth.add(expr=expr)
                    iis_mapping["enforce_growth"][counter] = (i, t)
                    gurobi_mapping[counter] = ("enforce_growth", (i, t))
                    counter += 1

        model.enforce_decline = pyo.ConstraintList()
        iis_mapping["enforce_decline"] = {}
        counter = 1
        for i in model.I:
            for t in model.T:
                expr = fns["enforce_decline"](model, i, t)
                if expr is not pyo.Constraint.Skip:
                    model.enforce_decline.add(expr=expr)
                    iis_mapping["enforce_decline"][counter] = (i, t)
                    gurobi_mapping[counter] = ("enforce_decline", (i, t))
                    counter += 1

        model.excess_storage_constraint = pyo.ConstraintList()
        iis_mapping["excess_storage_constraint"] = {}
        counter = 1
        for t in model.T:
            expr = fns["excess_storage_constraint"](model, t)
            if expr is not pyo.Constraint.Skip:
                model.excess_storage_constraint.add(expr=expr)
                iis_mapping["excess_storage_constraint"][counter] = t
                gurobi_mapping[counter] = ("excess_storage_constraint", t)
                counter += 1

        model.cdr_demand_constraint = pyo.ConstraintList()
        iis_mapping["cdr_demand_constraint"] = {}
        counter = 1
        for t in model.T:
            expr = fns["cdr_demand_constraint"](model, t)
            if expr is not pyo.Constraint.Skip:
                model.cdr_demand_constraint.add(expr=expr)
                iis_mapping["cdr_demand_constraint"][counter] = t
                gurobi_mapping[counter] = ("cdr_demand_constraint", t)
                counter += 1

        model.tech_limit_constraint = pyo.ConstraintList()
        iis_mapping["tech_limit_constraint"] = {}
        counter = 1
        for i in model.I:
            for t in model.T:
                expr = fns["tech_limit_constraint"](model, i, t)
                if expr is not pyo.Constraint.Skip:
                    model.tech_limit_constraint.add(expr=expr)
                    iis_mapping["tech_limit_constraint"][counter] = (i, t)
                    gurobi_mapping[counter] = ("tech_limit_constraint", (i, t))
                    counter += 1

        model.min_deploy_lower = pyo.ConstraintList()
        iis_mapping["min_deploy_lower"] = {}
        counter = 1
        for i in model.I:
            for t in model.T:
                expr = fns["min_deploy_lower"](model, i, t)
                if expr is not pyo.Constraint.Skip:
                    model.min_deploy_lower.add(expr=expr)
                    iis_mapping["min_deploy_lower"][counter] = (i, t)
                    gurobi_mapping[counter] = ("min_deploy_lower", (i, t))
                    counter += 1

        model.min_deploy_upper = pyo.ConstraintList()
        iis_mapping["min_deploy_upper"] = {}
        counter = 1
        for i in model.I:
            for t in model.T:
                expr = fns["min_deploy_upper"](model, i, t)
                if expr is not pyo.Constraint.Skip:
                    model.min_deploy_upper.add(expr=expr)
                    iis_mapping["min_deploy_upper"][counter] = (i, t)
                    gurobi_mapping[counter] = ("min_deploy_upper", (i, t))
                    counter += 1

        model.deploy_growth = pyo.ConstraintList()
        iis_mapping["deploy_growth"] = {}
        counter = 1
        for i in model.I:
            for t in model.T:
                expr = fns["deploy_growth"](model, i, t)
                if expr is not pyo.Constraint.Skip:
                    model.deploy_growth.add(expr=expr)
                    iis_mapping["deploy_growth"][counter] = (i, t)
                    gurobi_mapping[counter] = ("deploy_growth", (i, t))
                    counter += 1

        # === Solve Optimization -- three diagnostic changes vs. Run.py ===
        window_log_file = f"./Output/{OUTPUT_FOLDER}/{RUN_NAME}_gurobi_{start_year}_{end_year}.log"
        if os.path.exists(window_log_file):
            os.remove(window_log_file)  # Gurobi appends; start each window's log clean.

        solver.options["LogFile"] = window_log_file  # (1) Gurobi log file enabled
        solver.options["MIPGap"] = 1e-4  # (2) explicit MIPGap == Gurobi's own default
        solver.options["IterationLimit"] = 200000  # (3) 20,000 -> 200,000 (10x)
        solver.options["OptimalityTol"] = 1e-8  # unchanged from Run.py -- not one of the 3 asks

        window_solve_start = time.monotonic()
        result = solver.solve(model)
        window_solve_seconds = time.monotonic() - window_solve_start

        term_cond = result.solver.termination_condition
        gurobi_model = solver._solver_model
        try:
            final_gap = gurobi_model.MIPGap
        except Exception:
            final_gap = None

        window_record = {
            "window": f"{start_year}-{end_year}",
            "termination_condition": str(term_cond),
            "final_gap": final_gap,
            "solve_seconds": round(window_solve_seconds, 3),
            "log_file": window_log_file,
        }

        # Hard assertion: OPTIMAL, or the status + gap get recorded and
        # printed -- never silently accepted the way Run.py's infeasible-only
        # check would. The loop still continues so every window's status is
        # captured for the report (see module docstring).
        try:
            assert term_cond == pyo.TerminationCondition.optimal, (
                f"termination_condition={term_cond}, final_gap={final_gap}"
            )
            window_record["assertion"] = "PASSED (OPTIMAL)"
        except AssertionError as e:
            window_record["assertion"] = f"FAILED -- {e}"
            print(f"⚠️  Non-optimal termination in window {start_year}-{end_year}: {e}")

        window_diagnostics.append(window_record)
        windows_completed += 1

        if term_cond == pyo.TerminationCondition.infeasible:
            print(f"❌ Infeasibility detected in {start_year} - {end_year}. Skipping this period.")

            gurobi_model.computeIIS()
            gurobi_to_pyomo = {}
            for pyomo_con, gurobi_con in solver._pyomo_con_to_solver_con_map.items():
                gurobi_to_pyomo[gurobi_con] = pyomo_con

            with open(f"./Output/{OUTPUT_FOLDER}/{RUN_NAME}_IIS_CDR.txt", "a") as f:
                f.write(f"\n=== Window {start_year}-{end_year} ===\n")
                for c in gurobi_model.getConstrs():
                    if c.IISConstr and c in gurobi_to_pyomo:
                        pcon = gurobi_to_pyomo[c]
                        expr = expression_to_string(pcon.body)
                        lb = pcon.lower
                        ub = pcon.upper
                        if lb is not None and ub is not None and lb == ub:
                            eq = f"{expr} == {lb}"
                        elif ub is not None:
                            eq = f"{expr} <= {ub}"
                        else:
                            eq = f"{expr} >= {lb}"
                        f.write(f"{pcon.name}:\n  {eq}\n\n")

            infeasible_periods.append((start_year, end_year))
            continue

        seen_entries = set()
        penalty_demand = []
        penalty_estorage = []

        if DECISION_PERIOD > FORESIGHT:
            commit_year = end_year + 1
        else:
            if start_year + DECISION_PERIOD >= 2100:
                commit_year = start_year + DECISION_PERIOD + 1
            else:
                commit_year = start_year + DECISION_PERIOD

        for i in TECHNOLOGIES:
            for t in model.T:
                optimized_value = max(0, pyo.value(model.x[i, t]))

                if i not in previous_decision:
                    previous_decision[i] = {}
                if start_year <= t < commit_year:
                    previous_decision[i][t] = optimized_value

                if start_year <= t < commit_year:
                    if (t, i) not in seen_entries:
                        results.append(
                            {"Year": t, "Technology": i, "Optimized Deployment": optimized_value, "Source": "Optimized"}
                        )
                        seen_entries.add((t, i))

                    penalty_demand_cost = (params.penalty_cdr * pyo.value(model.unmet_cdr[t])) / 1e6
                    penalty_storage_cost = (params.penalty_storage * pyo.value(model.excess_storage[t])) / 1e6
                    total_cost = params.cost.get((i, t), 0) * optimized_value / 1e6

                    gross_discounted_cost_accum += total_cost / ((1 + DISCOUNT_RATE) ** (t - start_year))

                    detailed_costs.append(
                        {
                            "Year": t,
                            "Technology": i,
                            "Demand": params.cdr_demand[t],
                            "Storage Capacity": params.storage_capacity[t],
                            "Limits": params.limits[i, t],
                            "Optimized Deployment (MtCO₂)": optimized_value,
                            "Total Cost ($M)": total_cost,
                            "Penalty Demand": penalty_demand_cost if t not in penalty_demand else 0,
                            "Penalty Storage": penalty_storage_cost if t not in penalty_estorage else 0,
                            "Source": "Optimized",
                        }
                    )

                    if t not in penalty_demand:
                        penalty_demand.append(t)
                    if t not in penalty_estorage:
                        penalty_estorage.append(t)

        solved_years = sorted(previous_decision[next(iter(TECHNOLOGIES))].keys())
        last_known_year = solved_years[-1]
        next_start = start_year + DECISION_PERIOD
        if next_start == 2100:
            next_start = 2101

        gap_years = list(range(last_known_year + 1, min(next_start, final_year + 1)))
        if gap_years:
            extrapolated = extrapolate_missing_years(
                solved_values=previous_decision,
                technologies=TECHNOLOGIES,
                missing_years=gap_years,
                df_limits=df_long,
                max_growth=MAX_GROWTH_RATE,
                max_decline=MIN_DECLINE_RATE,
            )

            for i in TECHNOLOGIES:
                for y in gap_years:
                    previous_decision[i][y] = extrapolated[i][y]
            for i in TECHNOLOGIES:
                for y in gap_years:
                    results.append(
                        {"Year": y, "Technology": i, "Optimized Deployment": extrapolated[i][y], "Source": "Extrapolated"}
                    )

            for i in TECHNOLOGIES:
                for y in gap_years:
                    extrap_deployment = extrapolated[i][y]
                    unit_cost = last_known_unit_cost(detailed_costs=detailed_costs, tech=i, year=y)
                    extrap_total_cost = unit_cost * extrap_deployment / 1e6
                    detailed_costs.append(
                        {
                            "Year": y,
                            "Technology": i,
                            "Demand": params.cdr_demand[y],
                            "Storage Capacity": params.storage_capacity[y],
                            "Limits": params.limits[i, y],
                            "Optimized Deployment (MtCO₂)": extrap_deployment,
                            "Total Cost ($M)": extrap_total_cost,
                            "Penalty Demand": 0,
                            "Penalty Storage": 0,
                            "Source": "Extrapolated",
                        }
                    )

    total_elapsed = time.monotonic() - run_start

    optimized_results = pd.DataFrame(results)
    if not optimized_results.empty:
        dupes = optimized_results.duplicated(subset=["Year", "Technology"], keep=False)
        if dupes.any():
            optimized_results = optimized_results.drop_duplicates(subset=["Year", "Technology"])

    detailed_df = pd.DataFrame(detailed_costs)
    if detailed_df.empty:
        print("⚠️ No windows completed -- nothing to report.")
        detailed_dupes_count = 0
        cumulative_unmet = None
        peak_unmet = None
        peak_unmet_year = None
        total_demand_penalty = None
        total_storage_penalty = None
        global2030_npv_cost = None
    else:
        detailed_df = extrapolate_penalty(detailed_df, PENALTY_CDR, PENALTY_STORAGE, STORAGE_BASED_TECHNOLOGIES)
        detailed_df.to_excel(f"./Output/{OUTPUT_FOLDER}/{RUN_NAME}_Costs_CDR.xlsx", index=False)

        detailed_dupes = detailed_df.duplicated(subset=["Year", "Technology"], keep=False)
        detailed_dupes_count = int(detailed_dupes.sum())

        demand_by_year = detailed_df.groupby("Year")["Demand"].first()
        deployment_by_year = detailed_df.groupby("Year")["Optimized Deployment (MtCO₂)"].sum()
        unmet_by_year = (demand_by_year - deployment_by_year).clip(lower=0)
        demand_penalty_by_year = detailed_df.groupby("Year")["Penalty Demand"].sum()
        storage_penalty_by_year = detailed_df.groupby("Year")["Penalty Storage"].sum()

        global_base_year = min(years)
        global2030_npv_cost = (
            detailed_df["Total Cost ($M)"] / ((1 + DISCOUNT_RATE) ** (detailed_df["Year"] - global_base_year))
        ).sum()

        cumulative_unmet = float(unmet_by_year.sum())
        peak_unmet = float(unmet_by_year.max()) if not unmet_by_year.empty else 0.0
        peak_unmet_year = int(unmet_by_year.idxmax()) if unmet_by_year.max() > 0 else None
        total_demand_penalty = float(demand_penalty_by_year.sum())
        total_storage_penalty = float(storage_penalty_by_year.sum())

    # Verdict is about the SOLVER's termination status per window (the thing
    # under test), not about this script's own 30-minute time budget --
    # `stopped_early` (time budget) is reported separately in the manifest.
    # - every attempted window passed the OPTIMAL assertion -> "confirmed optimal"
    #   (but only if the time budget didn't cut the run short first: a clean
    #   partial pass isn't the same claim as a clean full pass)
    # - every attempted window failed it -> "stopped early" (systematically
    #   not reaching a proven optimum)
    # - some passed, some failed -> "mixed"
    non_optimal_windows = [w for w in window_diagnostics if w["assertion"] != "PASSED (OPTIMAL)"]
    if non_optimal_windows:
        verdict = "stopped early" if len(non_optimal_windows) == len(window_diagnostics) else "mixed"
    else:
        verdict = "confirmed optimal" if window_diagnostics and not stopped_early else "mixed"

    git_commit, git_dirty = _get_git_commit_info()
    manifest = {
        "run_id": RUN_NAME,
        "purpose": "Termination-status diagnostic re-solve of RunC_ITC_Sunset (finding 1, 2026-07-22 methodology review)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "solver": "gurobi",
        "solver_version": ".".join(str(part) for part in solver.version()),
        "input_file": INPUT_FILE,
        "scenario": scenario,
        "foresight": FORESIGHT,
        "decision_period": DECISION_PERIOD,
        "discount_rate": DISCOUNT_RATE,
        "max_growth_rate": MAX_GROWTH_RATE,
        "min_decline_rate": MIN_DECLINE_RATE,
        "penalty_cdr": PENALTY_CDR,
        "penalty_storage": PENALTY_STORAGE,
        "diagnostic_changes_vs_RunPy": {
            "1_gurobi_logfile": "enabled, one file per rolling window",
            "2_mipgap": "1e-4 (Gurobi default, now set explicitly; Run.py never sets it)",
            "3_iterationlimit": "200000 (Run.py's 20000 raised 10x)",
            "4_termination_assertion": "assert termination_condition == OPTIMAL per window; non-optimal windows recorded, not suppressed, loop continues",
        },
        "time_budget_seconds": TIME_BUDGET_SECONDS,
        "total_elapsed_seconds": round(total_elapsed, 1),
        "stopped_early_on_time_budget": stopped_early,
        "windows_completed": windows_completed,
        "windows_total_planned": len([sy for sy in start_years if min(sy + FORESIGHT - 1, max(years)) != sy]),
        "infeasible_periods": infeasible_periods,
        "window_diagnostics": window_diagnostics,
        "verdict": verdict,
        "results": {
            "global2030_npv_M": global2030_npv_cost,
            "cumulative_unmet_demand_MtCO2": cumulative_unmet,
            "peak_annual_unmet_MtCO2": peak_unmet,
            "peak_unmet_year": peak_unmet_year,
            "total_demand_penalty_M": total_demand_penalty,
            "total_storage_penalty_M": total_storage_penalty,
            "detailed_costs_duplicate_year_tech_rows": detailed_dupes_count,
        },
        "comparison_to_certified_RunC": CERTIFIED_RUNC,
    }

    with open(f"./Output/{OUTPUT_FOLDER}/{RUN_NAME}_run_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n=== Diagnostic complete: {verdict} ===")
    print(json.dumps(manifest["results"], indent=2))
    print(f"Manifest: ./Output/{OUTPUT_FOLDER}/{RUN_NAME}_run_manifest.json")

    return manifest


if __name__ == "__main__":
    main()
