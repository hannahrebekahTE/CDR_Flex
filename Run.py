import pandas as pd
import matplotlib.pyplot as plt
import pyomo.environ as pyo
from clean_data import process_scenario_data
from functions_params import make_functions, Params
import argparse
import numpy as np
import os
import json
import subprocess
from datetime import datetime, timezone
from pyomo.core.expr.visitor import expression_to_string

def _get_git_commit_info():
    """Return (short_hash, is_dirty) for the repo containing this file.

    Best-effort only: returns (None, None) if git isn't available or this
    file isn't in a git repo (e.g. a copied-out Output folder), so a missing
    git binary never breaks a run over a metadata nicety.
    """
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=repo_dir, text=True
        ).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo_dir, text=True
        ).strip())
        return commit, dirty
    except Exception:
        return None, None

def extrapolate_missing_years(solved_values, technologies, missing_years, df_limits, max_growth, max_decline):
    """
    Fill in deployment for years between windows that the optimizer never solved
    directly (the "blind" gap that opens up when decision_period > foresight, so a
    window commits further ahead than it can see). Extrapolates a straight line
    from the last two solved years, then clamps it: below by the decline rate,
    above by the growth rate (or, if the technology just switched on from zero,
    by continuing the same linear increment instead of a multiplicative rate,
    since multiplying zero-adjacent values by max_growth barely moves them), and
    finally by that year's technology limit. Below the 1% activation threshold
    with a non-increasing slope, snaps to exactly 0 rather than leaving a tiny
    nonzero residual.
    """

    extrapolated = {tech: {} for tech in technologies}

    for tech in technologies:
        years_known = sorted(solved_values[tech])

        if len(years_known) < 2:
            continue

        y1, y2 = years_known[-2], years_known[-1]
        v1, v2 = solved_values[tech][y1], solved_values[tech][y2]

        slope = (v2 - v1) / (y2 - y1)

        first_year = df_limits["Year"].min()

        first_limit_row = df_limits.loc[(df_limits["Year"] == first_year) & (df_limits["Technology"] == tech)]

        if not first_limit_row.empty:
            first_year_limit = first_limit_row["Limit"].iloc[0]
            min_threshold = 0.01 * first_year_limit
        else:
            min_threshold = 0

        for y in missing_years:
            if y > y2:
                projected = v2 + slope * (y - y2)
                prev_val = extrapolated[tech].get(y-1, v2)

                lower = prev_val * max_decline
                mult_upper = prev_val * max_growth

                activated = (v1 == 0 and v2 > 0)
                if activated:
                    linear_increment = v2 - v1
                    linear_upper = prev_val + linear_increment
                    upper = min(linear_upper, mult_upper)
                else:
                    upper = mult_upper

                value = min(max(projected, lower), upper)

                limit_row = df_limits.loc[(df_limits["Year"] == y) & (df_limits["Technology"] == tech)]
                if not limit_row.empty:
                    tech_limit = limit_row["Limit"].iloc[0]
                    value = min(max(value, 0), tech_limit)

                if value < min_threshold and slope <= 0:
                    value = 0.0

                extrapolated[tech][y] = value

    return extrapolated

def last_known_unit_cost(detailed_costs, tech, year):
    """
    Look back through already-recorded detailed_costs for the most recent year
    (at or before `year`) where this technology had nonzero optimized deployment,
    and return its implied $/MtCO2 unit cost. Used to price extrapolated years,
    which have a deployment value (from extrapolate_missing_years) but were never
    solved by the optimizer, so there is no model.x or params.cost lookup for them
    directly tied to that year's window. Returns 0 if no such year exists.
    """
    years = [
        d["Year"] for d in detailed_costs
        if d["Technology"] == tech and d["Year"] <= year
    ]
    if not years:
        return 0
    last_year = max(years)
    for d in reversed(detailed_costs):
        if d["Technology"] == tech and d["Year"] == last_year:
            deployment = d["Optimized Deployment (MtCO₂)"]
            if deployment > 0:
                return d["Total Cost ($M)"] * 1e6 / deployment
    return 0

def extrapolate_penalty(df, penalty_cdr, penalty_storage, storage_techs):
    """
    Assign demand and storage penalties to extrapolated years after the fact.
    Optimized years get their penalties from model.unmet_cdr / model.excess_storage
    directly in the solve loop below, but extrapolated years never went through the
    solver, so there is no such variable to read. This recomputes the same penalty
    logic from the extrapolated deployment totals and writes it onto the first row
    for each extrapolated year (one row per technology exists per year, but the
    penalty is a per-year, not per-technology, quantity).
    """
    # Demand penalty: total deployment < demand
    year_stats = (df.sort_values("Year").groupby("Year", as_index=True)
        .agg(
            Demand=("Demand", "first"),                              # DO NOT sum demand
            Deployment=("Optimized Deployment (MtCO₂)", "sum"),      # sum deployment
            Storage=("Storage Capacity", "first")))                  # DO NOT sum storage capacity

    year_stats["Demand Penalty"] = np.where(
        year_stats["Deployment"] < year_stats["Demand"],
        (year_stats["Demand"] - year_stats["Deployment"]) * penalty_cdr/1e6, 0.0)
    
    # Storage penalty: total storage < deployment
    storage_deployment = (df[df["Technology"].isin(storage_techs)].groupby("Year")["Optimized Deployment (MtCO₂)"].sum())

    year_stats["Storage Penalty"] = np.where(
        storage_deployment.reindex(year_stats.index, fill_value=0) > year_stats["Storage"],
        (storage_deployment.reindex(year_stats.index, fill_value=0) - year_stats["Storage"]) * penalty_storage / 1e6, 0.0)

    tol = 1e-6  # adjust as needed
    year_stats["Demand Penalty"] = np.where(year_stats["Demand Penalty"].abs() < tol,0.0,year_stats["Demand Penalty"])
    year_stats["Storage Penalty"] = np.where(year_stats["Storage Penalty"].abs() < tol, 0.0, year_stats["Storage Penalty"])

    idx = (df[df["Source"] == "Extrapolated"].groupby("Year").head(1).index)

    df.loc[idx, "Penalty Demand"] = year_stats.loc[df.loc[idx, "Year"], "Demand Penalty"].values
    df.loc[idx, "Penalty Storage"] = year_stats.loc[df.loc[idx, "Year"], "Storage Penalty"].values
    return df

final_year = 2100

def run(*, file_path, 
        scenario, 
        technologies, 
        storage_based_technologies,
        foresight,
        decision_period,
        discount_rate,
        max_growth_rate,
        min_decline_rate,
        penalty_cdr,
        penalty_storage,
        technology_colors,
        custom_order,output,
        output_folder,
        perfect_foresight=False,
        shock_year=None,
        shock_scenario=None):
    """
    The rolling-horizon engine. Steps foresight-year windows across 2030-2100 in
    increments of decision_period, building and solving a fresh Pyomo model per
    window (see functions_params.make_functions for the objective and constraints).
    Only the years through commit_year are kept as final results; the rest of a
    window's solved years exist only to inform the objective's foresight and are
    re-solved by the next window. previous_decision carries committed deployment
    forward so growth/decline constraints can see across window boundaries.
    Writes {output}_Processed_CDR.xlsx, {output}_Costs_CDR.xlsx, and a stacked-area
    PNG to ./Output/{output_folder}/.

    perfect_foresight: if True, skips the technology-inertia machinery entirely
    (the growth_active/is_deployed binaries and every constraint block tied to
    them), leaving a pure LP with demand, storage, and tech-limit constraints
    still active. This is the PF baseline for gamma = x / x_PF (thesis Eq. 3.21,
    p. 70): called with foresight = decision_period = 71 from __main__, it
    produces a single full-horizon window with no inertia. Confirmed against
    Thesis_FBR.pdf p. 70: "perfect foresight plus unconstrained growth is used
    as a perfect conditions scenario baseline" - i.e. PF = full horizon AND
    inertia off together, exactly what this flag does. See QUESTIONS_FOR_AUTHOR.md
    section A for the citation trail; no longer an open question.

    shock_year / shock_scenario: model the methods chapter's mid-century demand
    shock (Thesis_FBR.pdf p. 78: "a shift in CDR demand is introduced in 2065...
    This shock affects not only demand trajectory but the entire scenario
    structure"). If both are set, every window whose start_year >= shock_year is
    built from shock_scenario's data (already the resolved scenario dict, same
    shape as `scenario`) instead of the original `scenario`. Windows that
    straddle shock_year (start before it, end after it) keep the pre-shock
    scenario for their entire span; still an open question, see
    QUESTIONS_FOR_AUTHOR.md item 26. Note also item 27: this single-window PF
    baseline starts at 2030, before shock_year, so combining perfect_foresight
    with a shock currently never triggers the scenario switch - unresolved.
    """

    df = process_scenario_data(file_path, scenario)

    # Guard: the column selection in clean_data.select_scenario is substring-based
    # (see its docstring, and CLAUDE.md discrepancy #7) and can silently produce a
    # DataFrame missing an expected column, or a column that exists but is entirely
    # blank, if a sheet's naming doesn't match what the scenario dict expects. Fail
    # loudly here rather than letting the model build fail later with an opaque
    # KeyError or a constraint silently defaulting to 0.
    required_columns = ["CDR_Demand", "Storage_Capacity"]
    for tech in technologies:
        required_columns += [f"Cost_{tech}", f"Limit_{tech}", f"Subsidy_{tech}"]

    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise ValueError(
            f"process_scenario_data output is missing required column(s): {missing}. "
            "This usually means the substring match in clean_data.select_scenario did "
            "not find a matching column for this scenario/technology combination."
        )

    all_null = [c for c in required_columns if df[c].isna().all()]
    if all_null:
        raise ValueError(
            f"process_scenario_data output has all-null column(s): {all_null}. Check "
            "the corresponding sheet in Input_final.xlsx and the scenario selection "
            "in scenarios.json."
        )

    df.to_excel(f"./Output/{output_folder}/{output}_Processed_CDR.xlsx", index=False)

    df_limits = pd.read_excel(f"./Output/{output_folder}/{output}_Processed_CDR.xlsx")
    limit_cols = [c for c in df_limits.columns if c.startswith("Limit_")]
    df_long = df_limits.melt(id_vars= "Year", value_vars=limit_cols, var_name="Technology", value_name="Limit")
    df_long["Technology"] = df_long["Technology"].str.replace("Limit_", "", regex=False)

    years = sorted(df["Year"].tolist())

    # If a shock is configured, build the post-shock DataFrame once up front (not
    # per window) and validate it with the same column guard as the main df, so a
    # bad shock scenario fails immediately instead of surfacing mid-loop.
    df_shock = None
    if shock_year is not None and shock_scenario is not None:
        df_shock = process_scenario_data(file_path, shock_scenario)
        missing_shock = [c for c in required_columns if c not in df_shock.columns]
        if missing_shock:
            raise ValueError(
                f"process_scenario_data output for the shock scenario is missing "
                f"required column(s): {missing_shock}."
            )

    # === Initialize Results Storage ===
    results = []
    #previous_decision = {i: {t: 0 for t in years} for i in technologies}  # Set default to 0 instead of 1e-3
    previous_decision = {i: {} for i in technologies}

    solver = pyo.SolverFactory("gurobi", solver_io='python') # Change if not using Gurobi

    start_years = list(range(min(years), max(years) + 1, decision_period))
    infeasible_periods = []
    detailed_costs = []
    # Running total of gross (pre-subsidy) discounted cost across the whole
    # run. Incremented only inside the `start_year <= t < commit_year` guard
    # below (see the manifest section near the end of this function for why
    # that guard specifically, not `for t in model.T`, is what keeps this
    # from double-counting lookahead years a later window re-solves).
    gross_discounted_cost_accum = 0.0

    for start_year in start_years:
        # Ensure the last window covers all remaining years
        end_year = min(start_year + foresight - 1, max(years))
        if end_year == 2099:
            end_year = 2100
        if end_year != start_year:
            print(f"\n🔵 Optimizing for {start_year} - {end_year} 🔵")

            # Shock switch: windows starting at or after shock_year use the
            # post-shock scenario's data. A window that straddles shock_year
            # (start_year < shock_year <= end_year) keeps the pre-shock scenario
            # for its whole span; that straddling case is ambiguous and is an
            # open question in QUESTIONS_FOR_AUTHOR.md rather than a silent choice.
            window_df = df
            if df_shock is not None and start_year >= shock_year:
                window_df = df_shock

            # === Params object ===
            params = Params(dataframe=window_df,
                            years=years,
                            foresight=foresight,
                            decision_period=decision_period,
                            discount_rate=discount_rate,
                            max_growth_rate=max_growth_rate,
                            min_decline_rate=min_decline_rate,
                            penalty_cdr=penalty_cdr,
                            penalty_storage=penalty_storage,
                            technologies=technologies,
                            storage_based_technologies=storage_based_technologies,
                            # previous_decision carries committed values across the shock
                            # boundary unchanged - this is the stranded-asset behavior the
                            # workshop is built around: a post-shock window still starts
                            # its growth/decline constraints from what was committed under
                            # the pre-shock scenario, even though it is now optimizing
                            # against different costs/limits/demand.
                            previous_decision=previous_decision)
            
            # ✅ Create a New Model for Each Planning Window ===
            model = pyo.ConcreteModel()
            model.I = pyo.Set(initialize=technologies)
            model.T = pyo.Set(initialize=range(start_year, end_year + 1))

            # ✅ Define Decision Variables ===
            model.x = pyo.Var(model.I, model.T, domain=pyo.NonNegativeReals)  # CDR deployment
            model.excess_storage = pyo.Var(model.T, domain=pyo.NonNegativeReals)  # Excess storage usage
            model.unmet_cdr = pyo.Var(model.T, domain=pyo.NonNegativeReals) #Unmet CDR demand

            # ✅ Binary activation variables for constraints
            # Skipped under perfect_foresight: these binaries only exist to gate the
            # inertia constraints below, and declaring them with nothing constraining
            # them would just add unused integer variables to the solve.
            if not perfect_foresight:
                model.growth_active = pyo.Var(model.I, model.T, domain=pyo.Binary)
                model.is_deployed = pyo.Var(model.I, model.T, domain=pyo.Binary)

            # ✅ Objective Function ===
            fns = make_functions(params)
            model.obj = pyo.Objective(rule=fns["total_cost"], sense=pyo.minimize)

            iis_mapping = {}
            gurobi_mapping = {}

            # ✅ Constraints 1-4: technology inertia (growth/decline caps). Skipped
            # entirely under perfect_foresight, since these are exactly the
            # constraints that make the model a MILP instead of a pure LP; see
            # toy_pf.py for a small-scale demonstration of why that matters.
            if not perfect_foresight:
                # ✅ Constraint 1: Growth Constraints (Declared Before Solving)
                model.growth_activation_lower = pyo.ConstraintList()
                iis_mapping['growth_activation_lower'] = {}
                counter = 1
                for i in model.I:
                    for t in model.T:
                        expr = fns["growth_activation_lower"](model, i, t)
                        if expr is not pyo.Constraint.Skip:
                            model.growth_activation_lower.add(expr = expr)
                            iis_mapping['growth_activation_lower'][counter] = (i, t)
                            gurobi_mapping[counter] = ("growth_activation_lower", (i, t))
                            counter += 1

                model.growth_activation_upper = pyo.ConstraintList()
                iis_mapping['growth_activation_upper'] = {}
                counter = 1
                for i in model.I:
                    for t in model.T:
                        expr = fns["growth_activation_upper"](model, i, t)
                        if expr is not pyo.Constraint.Skip:
                            model.growth_activation_upper.add(expr = expr)
                            iis_mapping['growth_activation_upper'][counter] = (i, t)
                            gurobi_mapping[counter] = ("growth_activation_upper", (i, t))
                            counter += 1

                model.enforce_growth = pyo.ConstraintList()
                iis_mapping['enforce_growth'] = {}
                counter = 1
                for i in model.I:
                    for t in model.T:
                        expr = fns["enforce_growth"](model, i, t)
                        if expr is not pyo.Constraint.Skip:
                            model.enforce_growth.add(expr = expr)
                            iis_mapping['enforce_growth'][counter] = (i, t)
                            gurobi_mapping[counter] = ("enforce_growth", (i, t))
                            counter += 1

                # ✅ Constraint 4: Decline Constraint
                model.enforce_decline = pyo.ConstraintList()
                iis_mapping['enforce_decline'] = {}
                counter = 1
                for i in model.I:
                    for t in model.T:
                        expr = fns["enforce_decline"](model, i, t)
                        if expr is not pyo.Constraint.Skip:
                            model.enforce_decline.add(expr = expr)
                            iis_mapping['enforce_decline'][counter] = (i, t)
                            gurobi_mapping[counter] = ("enforce_decline", (i, t))
                            counter += 1

            # ✅  Constraint 5: Avoiding excess storage
            model.excess_storage_constraint = pyo.ConstraintList()
            iis_mapping['excess_storage_constraint'] = {}  
            counter = 1   
            for t in model.T:
                expr = fns["excess_storage_constraint"](model, t)
                if expr is not pyo.Constraint.Skip:
                    model.excess_storage_constraint.add(expr = expr)
                    iis_mapping['excess_storage_constraint'][counter] = t
                    gurobi_mapping[counter] = ("excess_storage_constraint", t)
                    counter += 1            


            # ✅  Constraint 6: Meeting CDR Demand
            model.cdr_demand_constraint = pyo.ConstraintList()
            iis_mapping['cdr_demand_constraint'] = {}  
            counter = 1   
            for t in model.T:
                expr = fns["cdr_demand_constraint"](model, t)
                if expr is not pyo.Constraint.Skip:
                    model.cdr_demand_constraint.add(expr = expr)
                    iis_mapping['cdr_demand_constraint'][counter] = t
                    gurobi_mapping[counter] = ("cdr_demand_constraint", t)
                    counter += 1
                    
            # ✅ Constraint 7: Technology Limit Constraint 
            model.tech_limit_constraint = pyo.ConstraintList()
            iis_mapping['tech_limit_constraint'] = {}  
            counter = 1               
            for i in model.I:
                for t in model.T:
                    expr = fns["tech_limit_constraint"](model, i, t)
                    if expr is not pyo.Constraint.Skip:
                        model.tech_limit_constraint.add(expr = expr)            
                        iis_mapping['tech_limit_constraint'][counter] = (i, t)
                        gurobi_mapping[counter] = ("tech_limit_constraint", (i, t))
                        counter += 1

            # ✅ Constraints tied to is_deployed: same reason as the growth/decline
            # block above, skipped entirely under perfect_foresight since
            # is_deployed is not even declared in that case.
            if not perfect_foresight:
                model.min_deploy_lower = pyo.ConstraintList()
                iis_mapping['min_deploy_lower'] = {}
                counter = 1
                for i in model.I:
                    for t in model.T:
                        expr = fns["min_deploy_lower"](model, i, t)
                        if expr is not pyo.Constraint.Skip:
                            model.min_deploy_lower.add(expr = expr)
                            iis_mapping['min_deploy_lower'][counter] = (i, t)
                            gurobi_mapping[counter] = ("min_deploy_lower", (i, t))
                            counter += 1

                model.min_deploy_upper = pyo.ConstraintList()
                iis_mapping['min_deploy_upper'] = {}
                counter = 1
                for i in model.I:
                    for t in model.T:
                        expr = fns["min_deploy_upper"](model, i, t)
                        if expr is not pyo.Constraint.Skip:
                            model.min_deploy_upper.add(expr = expr)
                            iis_mapping['min_deploy_upper'][counter] = (i, t)
                            gurobi_mapping[counter] = ("min_deploy_upper", (i, t))
                            counter += 1

                model.deploy_growth = pyo.ConstraintList()
                iis_mapping['deploy_growth'] = {}
                counter = 1
                for i in model.I:
                    for t in model.T:
                        expr = fns["deploy_growth"](model, i, t)
                        if expr is not pyo.Constraint.Skip:
                            model.deploy_growth.add(expr = expr)
                            iis_mapping['deploy_growth'][counter] = (i, t)
                            gurobi_mapping[counter] = ("deploy_growth", (i, t))
                            counter += 1

            # === Solve Optimization ===

            solver.options['IterationLimit'] = 20000   # Allow more iterations
            solver.options['OptimalityTol'] = 1e-8       # Require very high precision

            result = solver.solve(model)

            if result.solver.termination_condition == pyo.TerminationCondition.infeasible:
                print(f"❌ Infeasibility detected in {start_year} - {end_year}. Skipping this period.")

                gurobi_model = solver._solver_model  # Change to solver used
                
                # If not using Gurobi comment this section -----------------------------------
                gurobi_model.computeIIS()

                gurobi_to_pyomo = {}

                for pyomo_con, gurobi_con in solver._pyomo_con_to_solver_con_map.items():
                    gurobi_to_pyomo[gurobi_con] = pyomo_con

                with open(f"./Output/{output_folder}/{output}_IIS_CDR.txt", "a") as f:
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

                """If cdr_demand_constraint in IIS:
                    for t in infeasible_years:
                        x(t-1)*max_growth_rate"""
                # If not using Gurobi -------------------------------------------------------

                infeasible_periods.append((start_year, end_year))
                continue  # Skip storing results for this period
                
            # === Store Results ===
            seen_entries = set()

            penalty_demand = []
            penalty_estorage = []

            # commit_year marks the first year NOT kept from this window (results
            # below use start_year <= t < commit_year). Two cases:
            # - decision_period > foresight (the "blind" case, F < D): the window
            #   cannot see as far as it must commit, so there is nothing to hold
            #   back; commit everything solved (end_year + 1 keeps all of model.T).
            #   The remaining gap up to the next window's start is filled later by
            #   extrapolate_missing_years.
            # - decision_period <= foresight (rolling or myopic, F >= D): commit
            #   only the near decision_period years and let the next window
            #   re-solve the rest with fresh information. The "+1 if it lands on
            #   2100" nudge exists because the comparison below is a strict "<",
            #   so without it the final simulation year would be excluded from
            #   every window's commit range. See QUESTIONS_FOR_AUTHOR.md item 23
            #   for the related 2099 -> 2100 nudge on end_year.
            if decision_period > foresight:
                commit_year = end_year + 1
            else:
                if start_year + decision_period >= 2100:
                    commit_year = start_year + decision_period + 1
                else:
                    commit_year = start_year + decision_period

            for i in technologies:
                for t in model.T:
                    optimized_value = max(0, pyo.value(model.x[i, t]))

                    # ✅ Store only committed values (used for growth/decline continuity)
                    if i not in previous_decision:
                        previous_decision[i] = {}
                    if start_year <= t < commit_year:
                        previous_decision[i][t] = optimized_value

                    # ✅ Save only the years within the current decision period

                    if start_year <= t < commit_year:

                        if (t, i) not in seen_entries:
                            results.append({
                                "Year": t,
                                "Technology": i,
                                "Optimized Deployment": optimized_value,
                                "Source": "Optimized"
                            })
                            seen_entries.add((t, i))
            

                        # ✅ ✅ ✅ Add this block here (INSIDE the loop) 
                        penalty_demand_cost = (params.penalty_cdr * pyo.value(model.unmet_cdr[t]))/ 1e6 # $/MtCO2 * MtCO2/MtCO2 = $/MtCO2
                        penalty_storage_cost = (params.penalty_storage * pyo.value(model.excess_storage[t]))/ 1e6 # $/MtCO2 * MtCO2/MtCO2 = $/MtCO2
                        penalty_cost = penalty_demand_cost + penalty_storage_cost
                        total_cost = (params.cost.get((i, t),0) * optimized_value/ 1e6)  # $/MtCO₂ × MtCO₂ (1/MtCO2) = $/MtCO2
                        # Effective subsidy, mirroring the objective's max(cost - subsidy, 0)
                        # floor: a subsidy can never push a row's net cost below zero, so the
                        # recorded subsidy is capped at the row's gross unit cost.
                        subsidy_cost = (min(params.subsidy.get((i, t), 0), params.cost.get((i, t), 0))
                                        * optimized_value / 1e6)

                        # Gross (pre-subsidy) discounted cost, same base_year (start_year)
                        # and t as the objective in functions_params.py's total_cost() uses.
                        # This line must stay inside the start_year <= t < commit_year guard
                        # above -- moving it to the outer `for t in model.T` loop would sum
                        # lookahead years a later window re-solves and commits, double-counting.
                        gross_discounted_cost_accum += total_cost / ((1 + discount_rate) ** (t - start_year))

                        # save result
                        detailed_costs.append({
                            "Year": t,
                            "Technology": i,
                            "Demand": params.cdr_demand[t],
                            "Storage Capacity": params.storage_capacity[t],
                            "Limits": params.limits[i, t],
                            "Optimized Deployment (MtCO₂)": optimized_value,
                            "Total Cost ($M)": total_cost,
                            "Subsidy ($M)": subsidy_cost,
                            "Penalty Demand": penalty_demand_cost if t not in penalty_demand else 0,
                            "Penalty Storage": penalty_storage_cost if t not in penalty_estorage else 0,
                            "Source": "Optimized"
                        })

                        if t not in penalty_demand:
                            penalty_demand.append(t)
                        if t not in penalty_estorage:
                            penalty_estorage.append(t)

            # === EXTRAPOLATE MISSING YEARS HERE ===

            solved_years = sorted(previous_decision[next(iter(technologies))].keys())

            last_known_year = solved_years[-1]
            next_start = start_year + decision_period
            if next_start == 2100:
                next_start = 2101

            gap_years = list(range(last_known_year + 1, min(next_start, final_year + 1)))
            print(gap_years)
            if gap_years:
                extrapolated = extrapolate_missing_years(
                    solved_values=previous_decision,
                    technologies=technologies,
                    missing_years=gap_years, df_limits=df_long,
                    max_growth= max_growth_rate, max_decline= min_decline_rate
                )

                for i in technologies:
                    for y in gap_years:
                        previous_decision[i][y] = extrapolated[i][y]
                for i in technologies:
                    for y in gap_years:
                        results.append({
                            "Year": y,
                            "Technology": i,
                            "Optimized Deployment": extrapolated[i][y],
                            "Source": "Extrapolated"
                        })
            
            for i in technologies:
                for y in gap_years:
                    extrap_deployment = extrapolated[i][y]

                    unit_cost = last_known_unit_cost(
                        detailed_costs=detailed_costs,
                        tech=i,
                        year=y
                    )

                    extrap_total_cost = unit_cost * extrap_deployment / 1e6
                    # Same effective-subsidy cap as the Optimized branch, but against the
                    # extrapolated row's own unit cost.
                    extrap_subsidy_cost = (min(params.subsidy.get((i, y), 0), unit_cost)
                                           * extrap_deployment / 1e6)

                    detailed_costs.append({
                        "Year": y,
                        "Technology": i,
                        "Demand": params.cdr_demand[y],
                        "Storage Capacity": params.storage_capacity[y],
                        "Limits": params.limits[i, y],
                        "Optimized Deployment (MtCO₂)": extrap_deployment,
                        "Total Cost ($M)": extrap_total_cost,
                        "Subsidy ($M)": extrap_subsidy_cost,
                        "Penalty Demand": 0,
                        "Penalty Storage": 0,
                        "Source": "Extrapolated"
                    })

        # ✅ Convert and Save
        optimized_results = pd.DataFrame(results)
            
        if not optimized_results.empty:
            #optimized_results.to_excel(f"./Output/{output_folder}/{output}_Optimized_CDR.xlsx", index=False)
            print(f"✅ Results saved successfully! {len(optimized_results)} entries recorded.")
        else:
            print("⚠️ No valid results to save (model was infeasible).")
            
    print(optimized_results.head())  # Check for duplicate Years/Technologies
    
    # Check for duplicates
    dupes = optimized_results.duplicated(subset=["Year", "Technology"], keep=False)
    if dupes.any():
        print("⚠️ Duplicate (Year, Technology) entries found! Fixing...")
        optimized_results = optimized_results.drop_duplicates(subset=["Year", "Technology"])
        
        # === Print summary of feasibility ===
    if infeasible_periods:
        print("\n🚫 Infeasible periods detected in the following ranges:")
        for start, end in infeasible_periods:
            print(f" - {start} to {end}")
    else:
        print("\n✅ All optimization periods were feasible.")
        
    detailed_df = pd.DataFrame(detailed_costs)
    detailed_df = extrapolate_penalty(detailed_df, penalty_cdr, penalty_storage, storage_based_technologies)
    detailed_df.to_excel(f"./Output/{output_folder}/{output}_Costs_CDR.xlsx", index=False)

    # === Manifest results (tripwire first) ===
    # Direct check for the double-count failure mode the gross-cost accumulator
    # above is designed to avoid: if any (Year, Technology) pair appears more
    # than once here, a window boundary overlapped and gross_discounted_cost_accum
    # is not trustworthy.
    detailed_dupes = detailed_df.duplicated(subset=["Year", "Technology"], keep=False)
    if detailed_dupes.any():
        print(f"⚠️ {detailed_dupes.sum()} duplicate (Year, Technology) rows in detailed_costs "
              f"-- gross_discounted_cost_accum is likely double-counted. Investigate before trusting it.")

    # Penalty columns are written once per year, to whichever technology's row
    # the solve loop processed first for that year -- not to every row, and not
    # reliably the row groupby treats as "first" (that follows Technology's sort
    # order, not solve order). Sum across the year's six rows: the other five
    # are 0, so .sum() recovers the single written value; .first() can silently
    # pick a zero row instead. Demand, by contrast, genuinely is the same value
    # on every row for a given year, so .first() is correct there specifically.
    demand_by_year = detailed_df.groupby("Year")["Demand"].first()
    deployment_by_year = detailed_df.groupby("Year")["Optimized Deployment (MtCO₂)"].sum()
    unmet_by_year = (demand_by_year - deployment_by_year).clip(lower=0)
    demand_penalty_by_year = detailed_df.groupby("Year")["Penalty Demand"].sum()
    storage_penalty_by_year = detailed_df.groupby("Year")["Penalty Storage"].sum()

    # Standard single-base-year NPV, discounting every row back to the run's
    # global start year rather than each rolling window's own start (which is
    # what gross_discounted_cost_accum / per_window_objective_M reflects). No
    # window-boundary reconstruction needed here -- just Year vs. min(years).
    # See the cost_discounting_note below for why these two numbers differ.
    global_base_year = min(years)
    global2030_npv_cost = (
        detailed_df["Total Cost ($M)"] / ((1 + discount_rate) ** (detailed_df["Year"] - global_base_year))
    ).sum()

    # === Run manifest (provenance) ===
    # Every field the F-Model Run Tracker asks for, captured at run time
    # instead of reconstructed afterward from source code or a note.
    git_commit, git_dirty = _get_git_commit_info()
    manifest = {
        "run_id": output,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "solver": "gurobi",
        "solver_version": ".".join(str(part) for part in solver.version()),
        "input_file": file_path,
        "scenario": scenario,
        "foresight": foresight,
        "decision_period": decision_period,
        "discount_rate": discount_rate,
        "max_growth_rate": max_growth_rate,
        "min_decline_rate": min_decline_rate,
        "penalty_cdr": penalty_cdr,
        "penalty_storage": penalty_storage,
        "technologies": technologies,
        "storage_based_technologies": storage_based_technologies,
        "results": {
            "per_window_objective_M": gross_discounted_cost_accum,
            "global2030_npv_M": global2030_npv_cost,
            "cost_discounting_note": (
                "per_window_objective_M and global2030_npv_M differ (~6.6x for RunA) "
                "because functions_params.py's total_cost() sets base_year = min(model.T), "
                "which resets to each rolling window's own start year rather than a single "
                "global base. per_window_objective_M is what the solver actually optimizes "
                "against, window by window; global2030_npv_M is the standard single-base-year "
                "NPV and matches the F-Model Run Tracker's existing 'gross discounted cost' "
                "figures exactly. See the addendum in "
                "'CDR-Flex Demand-Penalty Reconciliation -- 2026-07-22.md' and "
                "QUESTIONS_FOR_AUTHOR.md item 29 for the full mechanism and why this is "
                "not just a reporting choice."
            ),
            "detailed_costs_duplicate_year_tech_rows": int(detailed_dupes.sum()),
            "cumulative_unmet_demand_MtCO2": float(unmet_by_year.sum()),
            "peak_annual_unmet_MtCO2": float(unmet_by_year.max()) if not unmet_by_year.empty else 0.0,
            "peak_unmet_year": int(unmet_by_year.idxmax()) if unmet_by_year.max() > 0 else None,
            "total_demand_penalty_M": float(demand_penalty_by_year.sum()),
            "total_storage_penalty_M": float(storage_penalty_by_year.sum()),
            "subsidy_savings_M": None,
            "subsidy_savings_note": (
                "Not computable from a single run: subsidy changes the optimal "
                "deployment path itself, not just a fixed dollar offset. Requires "
                "comparing against a paired run at the same demand level with "
                "subsidy off -- see experiments/subsidy_experiment.py."
            ),
        },
    }
    with open(f"./Output/{output_folder}/{output}_run_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    # === Visualization ===
    pivot_df = (optimized_results.pivot(index="Year", columns="Technology", values="Optimized Deployment")
                .reindex(columns=custom_order).sort_index())
    pivot_df = pivot_df.reindex(columns=custom_order)

    # Identify gaps in years
    years = pivot_df.index.to_numpy()
    gaps = np.where(np.diff(years) > 1)[0]
    feasible_years = pivot_df.index.to_numpy()
    all_years = np.arange(feasible_years.min(), feasible_years.max() + 1)
    infeasible_years = np.setdiff1d(all_years, feasible_years)
    total_deployment = pivot_df.sum(axis=1)

    # Insert NaN rows after gaps
    blocks = []
    for i, year in enumerate(pivot_df.index):
        blocks.append(pivot_df.loc[[year]])  # ← keep as DataFrame
        if i in gaps:
            nan_block = pd.DataFrame(np.nan, index=[year + 0.5], columns=pivot_df.columns)
            blocks.append(nan_block)

    pivot_df_gap = pd.concat(blocks)

    plt.figure(figsize=(12, 6))
    plt.stackplot(
        pivot_df_gap.index, 
        pivot_df_gap.T,  
        labels=custom_order,  
        colors=[technology_colors[tech] for tech in custom_order]
    )

        # Shade infeasible years
    for y in infeasible_years:
        prev_years = feasible_years[feasible_years < y]
        if len(prev_years) == 0:
            continue

        y_prev = prev_years.max()
        height = total_deployment.loc[y_prev]
        plt.fill_between([y - 0.5, y + 0.5], 0, height, facecolor="none",
                           hatch="///", edgecolor="grey", linewidth=0, zorder = 5)
        
    plt.xlabel("Year")
    plt.ylabel("Optimized Deployment (MtCO₂/year)")
    plt.title(f"Optimized CDR Deployment with {params.foresight}-Year Foresight, Decision Interval of {params.decision_period} years and {round((params.max_growth_rate-1)*100,0)}% growth")

    handles, labels = plt.gca().get_legend_handles_labels()
    ordered_handles_labels = [(handles[custom_order.index(lbl)], lbl) for lbl in labels]
    ordered_handles, ordered_labels = zip(*ordered_handles_labels)
    plt.legend(ordered_handles, ordered_labels, title="CDR Technology", bbox_to_anchor=(1.05, 1), loc='upper left')

    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"./Output/{output_folder}/{output}")
    #plt.show()
    plt.close()

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Pathway Script")
    parser.add_argument("-i", "--input", help="Input file", required=True)
    parser.add_argument("-o", "--output", help="Output Scenario", required=True)
    parser.add_argument("-s", "--scenario", help="Scenario choice", required=True)
    parser.add_argument("--perfect-foresight", action="store_true",
                         help="Run the perfect-foresight baseline: single 2030-2100 "
                              "window, inertia constraints off (pure LP). Overrides "
                              "foresight/decision_period to 71/71.")
    parser.add_argument("--shock-year", type=int, default=None,
                         help="Year at or after which windows switch to --shock-scenario's "
                              "data (models the methods chapter's mid-century demand shock). "
                              "Must be provided together with --shock-scenario.")
    parser.add_argument("--shock-scenario", default=None,
                         help="Scenario key in scenarios.json to switch to at --shock-year. "
                              "Must be provided together with --shock-year.")
    parser.add_argument("--subsidy", default=None, choices=["Low", "Medium", "High"],
                         help="Override the scenario's Subsidy level independently of its "
                              "demand level (e.g. run 'high' demand with 'Medium' subsidy). "
                              "In scenarios.json, subsidy level is otherwise locked to the "
                              "scenario's demand level, so this is needed to combine, for "
                              "example, high demand with a subsidy input file that only "
                              "populates the Medium column. Requires an -i input file whose "
                              "Subsidy sheet actually has nonzero values at this level.")
    args = parser.parse_args()

    if (args.shock_year is None) != (args.shock_scenario is None):
        raise SystemExit("--shock-year and --shock-scenario must be provided together.")
    # Use a different name than the built-in `input` to avoid shadowing
    # the Python built-in function. This prevents accidental bugs when
    # calling `input()` elsewhere in the script or libraries.
    input_arg = args.input
    output = args.output
    scenario_choice = args.scenario
 
    output_folder = "Results" 

    import json
    with open("scenarios.json", "r") as f:
        scenarios = json.load(f)

    if scenario_choice in scenarios:
        scenario = scenarios[scenario_choice]
    else:
        raise

    shock_scenario_dict = None
    if args.shock_scenario is not None:
        if args.shock_scenario not in scenarios:
            raise SystemExit(f"--shock-scenario '{args.shock_scenario}' not found in scenarios.json.")
        shock_scenario_dict = scenarios[args.shock_scenario]

    # Normalize the input file path to avoid accidental double-prefixing
    # (e.g., "./Input/Input/myfile.xlsx"). Behavior:
    # - If the user passed an absolute path, use it directly.
    # - If the passed path already exists on disk, use it directly.
    # - If the passed value contains a directory portion (e.g. "subdir/file.xlsx"),
    #   keep it as provided.
    # - Otherwise, assume the file is located under ./Input/ and prefix accordingly.
    # This makes CLI usage flexible while preventing FileNotFoundError caused
    # by an extra `Input/` prefix.
    if os.path.isabs(input_arg) or os.path.exists(input_arg) or os.path.dirname(input_arg) != "":
        file_path = input_arg
    else:
        file_path = os.path.join(".", "Input", input_arg)
    
    technologies = ["DACCS", "BECCS", "OAE", "AR", "EW", "BC"]
    storage_based_technologies = ["DACCS", "BECCS"]

    if args.subsidy is not None:
        # Override Subsidy level independently of demand level. scenarios.json
        # otherwise locks them together (e.g. "high" demand always pairs with
        # "High" subsidy), so without this a scenario like high demand + Medium
        # subsidy is unreachable even with a populated subsidy input file.
        scenario = dict(scenario)
        scenario["Subsidy"] = {tech: args.subsidy for tech in technologies}

    max_growth_rate = 1.1
    min_decline_rate = 0.9
    foresight = 70
    decision_period=35

    if args.perfect_foresight:
        # Single window covering the full horizon; see run()'s perfect_foresight
        # docstring for what this does and does not turn off.
        foresight = 71
        decision_period = 71

    discount_rate = 0.05
    penalty_cdr = 500000000 #$/MtCO2 = $500 Millions/Mt
    penalty_storage = 500000000 #$/MtCO2 = $500 Millions/Mt
    
    # Define custom colors for each technology
    technology_colors = {
        'DACCS': 'maroon',   
        'BECCS': 'darkgreen',      
        'OAE': 'cornflowerblue',              
        'BC': 'purple',
        'AR': 'limegreen',         
        'EW': 'slategray'         
    }
    
    # Define the **desired order** of technologies in the stacked plot and legend
    custom_order = ['AR', 'BC' , 'EW','BECCS', 'OAE', 'DACCS']
    
    run(
        file_path = file_path,
        scenario = scenario,
        technologies = technologies,
        storage_based_technologies = storage_based_technologies,
        foresight = foresight,
        decision_period = decision_period,
        discount_rate = discount_rate,
        max_growth_rate = max_growth_rate,
        min_decline_rate = min_decline_rate,
        penalty_cdr = penalty_cdr,
        penalty_storage = penalty_storage,
        technology_colors = technology_colors,
        custom_order = custom_order,
        output = output,
        output_folder = output_folder,
        perfect_foresight = args.perfect_foresight,
        shock_year = args.shock_year,
        shock_scenario = shock_scenario_dict
    )

# Run with:
# python Run.py -i <input_file_name> -s <scenario_input(low,mod,high)> -o <output_file_name>
#
# Perfect-foresight baseline (inertia off, single window, PF per thesis Eq. 3.21, p. 70):
# python Run.py -i <input_file_name> -s <scenario_input(low,mod,high)> -o <output_file_name> --perfect-foresight
#
# Full-horizon foresight with inertia kept (the other candidate PF definition;
# see QUESTIONS_FOR_AUTHOR.md): same command without --perfect-foresight, but
# foresight and decision_period would need to be exposed as CLI args to reach
# 71/71 without editing the hardcoded values above.
#
# 2065 demand shock (placeholder values pending Fernanda's answer on the real
# shock definition, QUESTIONS_FOR_AUTHOR.md item 7):
# python Run.py -i <input_file_name> -s mod -o <output_file_name> --shock-year 2065 --shock-scenario high