"""
experiments/branch_validation_termination_diagnostic.py

Termination-status diagnostic re-solve of the five BranchValidation runs
(PF_baseline, Rolling_F25D10_g10, Rolling_F25D10_g2_5, Blind_F10D25_g10,
Blind_F10D25_g2_5).

WHY THIS EXISTS
---------------
`experiments/runC_termination_diagnostic.py` (2026-08-10) established that
RunC_ITC_Sunset's 82.6 MtCO2 shortfall is not a solver artifact: all 14
rolling windows terminated OPTIMAL with gaps at or near zero, and results
were bit-identical under a 10x IterationLimit and an explicit MIPGap.

That verdict covers RunC ONLY -- rolling F10/D5. The five BranchValidation
runs record no termination status at all (their manifests contain the word
"optimal" only inside an unrelated prose note about subsidy savings), yet
they are the runs that produce every cost-of-inflexibility ratio we quote:
the 1.58x build-cost figure, the 5.67x discounted-penalty reconstruction of
the thesis's "more than five times", and the per-window base-year
comparison.

Window size argues for checking rather than assuming. RunC solves 10-year
windows. Rolling_F25D10 solves 25-year windows and PF_baseline solves a
single 71-year window -- substantially larger MILPs, and therefore the more
plausible place to hit Run.py's uncaptured `IterationLimit = 20000` cap.
Run.py only ever tests for `TerminationCondition.infeasible`, so an
iteration-limited incumbent is accepted silently.

WHAT THIS DOES
--------------
Duplicates the rolling-horizon solve loop (identical variable, constraint,
and objective construction, reusing Run.py's own unmodified helpers) so the
same four diagnostic changes used for RunC can be applied without touching
the certified code path:

  1. Gurobi log file enabled, one per rolling window per run.
  2. MIPGap set explicitly to Gurobi's own default (1e-4); Run.py never
     sets it at all.
  3. IterationLimit raised 10x: 20,000 -> 200,000. Raised rather than
     removed, to keep a runaway guard while ruling out the original cap.
  4. A hard per-window assertion that termination status is OPTIMAL.
     Non-optimal windows are recorded and printed, never suppressed. The
     loop continues past a failure so every window's status is captured.

Certified comparison values are read at runtime from the existing
Output/BranchValidation/*_Costs_CDR.xlsx files rather than hardcoded, so
this cannot silently drift out of sync with what is on disk.

Does NOT modify Run.py, functions_params.py, clean_data.py, scenarios.json,
or any Input/*.xlsx. Writes to Output/BranchValidationTermination/, leaving
the certified Output/BranchValidation/* artifacts untouched.

Run from the repo root:
    python -m experiments.branch_validation_termination_diagnostic

Optionally restrict to a subset (useful if you are short on time -- the two
Rolling configs are the highest-value targets since they have the largest
per-window MILPs among the multi-window runs):
    python -m experiments.branch_validation_termination_diagnostic Rolling_F25D10_g10 Rolling_F25D10_g2_5

CAUTION for future editors: importing experiments.subsidy_experiment is safe
(its run_all() is guarded by `if __name__ == "__main__"`), but running that
module with -m executes the full RunA/B/C harness against Output/SubsidyTest/.
Do not do that by accident.
"""

# ---------------------------------------------------------------------------
# BEGINNER'S GUIDE TO THIS FILE
# ---------------------------------------------------------------------------
# Added for a reader who knows CDR and climate policy well but is new to
# Pyomo, MILP solvers, and Gurobi. If that vocabulary is already familiar,
# skip straight to the imports below. The comments further down point back
# to these ideas the first time each one shows up in actual code.
#
# Pyomo is a Python library for DESCRIBING an optimization problem: decision
# variables, an objective to minimize or maximize, and constraints the
# solution has to obey. Pyomo does not solve anything itself. It builds a
# structured description of the problem and hands that description to a
# separate solver program, here Gurobi, which does the actual math.
#
# MILP stands for Mixed-Integer Linear Program. "Mixed-integer" means some
# decision variables are continuous numbers (how many MtCO2/yr of DACCS to
# deploy) and others are restricted to whole numbers, almost always 0 or 1
# here (a binary "switch" variable, like "is this technology meaningfully
# active this year?"). "Linear" means every constraint and the objective are
# sums of variables times constants, never one variable multiplied by
# another. Binary variables are what turn a problem from a plain LP (Linear
# Program) into a MILP, and they are also what makes MILPs much harder to
# solve: instead of one smooth search, the solver has to explore a tree of
# "what if this switch is 0" versus "what if it is 1" branches. That tree
# search is exactly what IterationLimit, MIPGap, and termination status
# (below) are all about.
#
# Rolling horizon: this model does not solve 2030 through 2100 in one shot.
# It solves a short window (say, 10 years), locks in some of those years as
# committed decisions, slides the window forward, and solves again with the
# committed years as a fixed starting point. That is what the "for
# start_year in start_years" loop in run_one() below is doing. It mimics a
# planner who can only see a limited number of years ahead and has to revise
# the plan periodically as new information arrives, rather than a planner
# with perfect knowledge of the whole century at once (that all-in-one-
# window case is the PF_baseline, "perfect foresight," config below).
#
# Termination status: after Gurobi stops working on a MILP, it reports why
# it stopped. "Optimal" means it has mathematically proven no better
# solution exists. Any other status means it stopped for a different
# reason, most often because a limit was hit (too many iterations, too much
# time) before a proof of optimality was reached. In that case Gurobi still
# hands back its best solution so far, called the incumbent, but nothing
# guarantees that incumbent is actually the best possible answer. The bug
# this whole file exists to check for is code that uses the incumbent
# without ever looking at the termination status, silently treating "best
# we found before giving up" the same as "provably the best there is."
#
# MIPGap: while Gurobi searches, it tracks two numbers, an upper bound (the
# best solution actually found so far) and a lower bound (the best proof yet
# of how good a solution COULD be). For a minimization problem the true
# answer sits somewhere between them, and the gap between the two numbers
# shrinks as the search continues. MIPGap is the gap size at which Gurobi is
# allowed to stop and call the incumbent good enough, even without closing
# the gap all the way to zero. Gurobi's own default is 1e-4 (0.01 percent).
# This file sets that default explicitly instead of leaving it implicit, so
# the number is visible in the log rather than assumed.
#
# IterationLimit: a hard cap on how much simplex-solver work Gurobi is
# allowed to do while solving the linear relaxations inside its search tree,
# independent of whether the gap has closed. Run.py sets this to 20,000 and
# never checks whether a solve actually finished before hitting it. This
# file raises the cap 10x, to 200,000, as a way of testing whether 20,000
# was ever really the thing cutting a solve short.
#
# IIS, Irreducible Inconsistent Subsystem: when a MILP is infeasible (no
# assignment of the variables satisfies every constraint at once), Gurobi
# can compute the smallest subset of constraints that are still, together,
# impossible to satisfy. That subset is the IIS. It is a debugging tool: it
# points at the specific rules fighting each other, instead of leaving you
# to guess among every constraint in the model.
# ---------------------------------------------------------------------------

import os
import sys
import json
import time
from datetime import datetime, timezone

import pandas as pd
import pyomo.environ as pyo  # Pyomo's main modeling API: Var, Set, Objective, Constraint, and so on all live here.
from pyomo.core.expr.visitor import expression_to_string  # turns a Pyomo constraint expression back into a readable string; used only when writing out an IIS below

# Repo layout note: this file lives in experiments/, one level below the
# repo root where Run.py, clean_data.py, and functions_params.py live. This
# line adds that parent directory to Python's module search path, so the
# plain `from Run import ...` a few lines down can find Run.py at all.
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
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OUTPUT_FOLDER = "BranchValidationTermination"  # this diagnostic's own output folder
CERTIFIED_FOLDER = "BranchValidation"  # the trusted, already-published run outputs; read from, never written to
INPUT_FILE = "./Input/Input_final.xlsx"
SCENARIO_KEY = "mod"

DISCOUNT_RATE = 0.05
# PENALTY_CDR and PENALTY_STORAGE are not physical costs. They are large
# per-MtCO2 dollar amounts added to the objective whenever the model fails
# to meet demand (PENALTY_CDR) or exceeds storage capacity (PENALTY_STORAGE).
# Making them huge is how the model is told "avoid this outcome if at all
# possible," while keeping the problem solvable: a hard "never allow this"
# constraint could make the whole model infeasible if demand truly cannot be
# met in some year, whereas a penalty just makes failing to meet it very
# expensive instead, so the solver can still return an answer.
PENALTY_CDR = 500_000_000
PENALTY_STORAGE = 500_000_000

# Per-run time budget and overall budget. The loop stops before starting a
# new window (or a new run) once the relevant budget is exceeded, and writes
# up whatever completed.
RUN_TIME_BUDGET_SECONDS = 30 * 60
TOTAL_TIME_BUDGET_SECONDS = 2 * 60 * 60

# Parameters recovered from each certified run's own manifest
# (Output/BranchValidation/<run_id>_run_manifest.json, git_commit 311fea5).
#
# foresight (F) and decision_period (D) are the rolling-horizon knobs from
# the beginner's guide above: F is how many years ahead each window is
# allowed to see, D is how many of those years get locked in as committed
# before the window slides forward and re-solves.
#   - PF_baseline: F = D = 70, one window covering the whole horizon.
#     Nothing is rolling here; this is the "perfect foresight" case.
#   - Rolling_F25D10: F (25) > D (10). The model sees 15 years further than
#     it commits to, a realistic "plan ahead, then revise" case.
#   - Blind_F10D25: F (10) < D (25). The model commits to MORE years than it
#     can see, locking in a decade and a half of decisions after only a
#     10-year look-ahead. This is the "lock-in," or stranded-asset, case:
#     the opposite of planning ahead.
#
# max_growth_rate and min_decline_rate cap how fast deployment of any one
# technology can rise or fall year over year. A "g10" config allows 10
# percent per year growth and decline; "g2_5" is a much tighter 2.5 percent
# per year, meaning much more inertia and much less freedom to react.
CONFIGS = [
    {
        "run_id": "PF_baseline",
        "foresight": 70,
        "decision_period": 70,
        "max_growth_rate": 1000,
        "min_decline_rate": 0.0001,
    },
    {
        "run_id": "Rolling_F25D10_g10",
        "foresight": 25,
        "decision_period": 10,
        "max_growth_rate": 1.1,
        "min_decline_rate": 0.9,
    },
    {
        "run_id": "Rolling_F25D10_g2_5",
        "foresight": 25,
        "decision_period": 10,
        "max_growth_rate": 1.025,
        "min_decline_rate": 0.975,
    },
    {
        "run_id": "Blind_F10D25_g10",
        "foresight": 10,
        "decision_period": 25,
        "max_growth_rate": 1.1,
        "min_decline_rate": 0.9,
    },
    {
        "run_id": "Blind_F10D25_g2_5",
        "foresight": 10,
        "decision_period": 25,
        "max_growth_rate": 1.025,
        "min_decline_rate": 0.975,
    },
]

# Relative tolerance for calling a reproduced value "identical". The RunC
# diagnostic came back bit-identical; anything above this is worth a look.
MATCH_RTOL = 1e-9


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def summarize_costs_file(path):
    """Derive the comparison metrics from a *_Costs_CDR.xlsx file.

    Used both for the certified runs (to build the expected values) and for
    this diagnostic's own output, so the two are computed identically.
    """
    d = pd.read_excel(path)
    # The Costs_CDR file has one row per (Year, Technology) pair. Demand is
    # the same number repeated on every technology's row for a given year,
    # so groupby(...).first() just reads it once instead of adding it up six
    # times. Deployment IS technology-specific, so .sum() adds all six
    # technologies together to get total deployment for that year.
    demand_by_year = d.groupby("Year")["Demand"].first()
    deployment_by_year = d.groupby("Year")["Optimized Deployment (MtCO₂)"].sum()
    # "Unmet demand" for a year is whatever demand is left after deployment,
    # floored at 0 so a year where deployment exceeds demand does not count
    # as a negative shortfall.
    unmet_by_year = (demand_by_year - deployment_by_year).clip(lower=0)

    base = int(demand_by_year.index.min())
    # Net present value (NPV): a dollar spent in 2030 and a dollar spent in
    # 2090 are not treated as equally costly, because costs further in the
    # future are discounted. Dividing each year's cost by (1 + discount
    # rate) raised to the number of years since the base year converts every
    # year's cost into "2030-equivalent dollars" before they get summed.
    npv = (d["Total Cost ($M)"] / ((1 + DISCOUNT_RATE) ** (d["Year"] - base))).sum()

    return {
        "global2030_npv_M": float(npv),
        "cumulative_unmet_demand_MtCO2": float(unmet_by_year.sum()),
        "peak_annual_unmet_MtCO2": float(unmet_by_year.max()) if not unmet_by_year.empty else 0.0,
        "peak_unmet_year": int(unmet_by_year.idxmax()) if unmet_by_year.max() > 0 else None,
        "total_demand_penalty_M": float(d["Penalty Demand"].sum()),
        "total_storage_penalty_M": float(d["Penalty Storage"].sum()),
        "cumulative_deployment_MtCO2": float(deployment_by_year.sum()),
    }


def compare_to_certified(reproduced, certified):
    """Field-by-field comparison; returns (verdict, per-field detail).

    "certified" is the trusted, already-published set of numbers, read from
    Output/BranchValidation/ (the folder this diagnostic never writes to).
    "reproduced" is what this diagnostic's own re-solve produced for the
    same run. If the model, code, and inputs are truly unchanged, re-solving
    should reproduce the certified numbers almost exactly, so a mismatch
    here is a real signal, not just numerical noise: MATCH_RTOL is 1e-9,
    far tighter than any Gurobi solve tolerance in play elsewhere in this
    file (MIPGap 1e-4, OptimalityTol 1e-8).
    """
    detail = {}
    all_match = True
    for key, exp in certified.items():
        got = reproduced.get(key)
        if exp is None or got is None:
            match = exp == got
            delta = None
        elif isinstance(exp, int) and isinstance(got, int):
            match = exp == got
            delta = got - exp
        else:
            delta = got - exp
            denom = abs(exp) if abs(exp) > 0 else 1.0
            # Relative difference, not absolute: a delta of 1 MtCO2 means
            # something different for a run with 0.8 MtCO2 of unmet demand
            # than for one with 80 MtCO2, so the raw delta is scaled by the
            # certified value's own size before comparing it to the
            # tolerance.
            match = abs(delta) / denom <= MATCH_RTOL
        detail[key] = {
            "certified": exp,
            "reproduced": got,
            "delta": delta,
            "match": bool(match),
        }
        all_match = all_match and bool(match)
    return ("identical" if all_match else "DIVERGED"), detail


# A Pyomo ConstraintList is a growable collection of constraints added one
# at a time in a loop, as opposed to pyo.Constraint(model.I, model.T,
# rule=...), which builds a constraint automatically from a single rule
# function applied to every (i, t) pair at once. ConstraintList is used here
# (and in Run.py) because some rule functions return the sentinel
# pyo.Constraint.Skip for certain (i, t) combinations, for example nothing
# constrains growth in the very first year of the whole simulation, since
# there is no prior year to grow from, and ConstraintList lets those Skips
# simply be left out rather than needing an empty placeholder constraint.
#
# Constraint construction order, copied EXACTLY from Run.py. Order matters:
# it fixes the row ordering of the matrix handed to Gurobi, which determines
# which optimum the solver lands on when the problem is degenerate. Building
# these in a different order would risk a spurious "DIVERGED" verdict that
# reflects only a reshuffled model, not a real difference. Do not regroup by
# index type -- the interleaving of year-indexed constraints at positions 5-6
# is deliberate.
CONSTRAINT_BUILD_ORDER = [
    ("growth_activation_lower", "tech_year"),
    ("growth_activation_upper", "tech_year"),
    ("enforce_growth", "tech_year"),
    ("enforce_decline", "tech_year"),
    ("excess_storage_constraint", "year"),
    ("cdr_demand_constraint", "year"),
    ("tech_limit_constraint", "tech_year"),
    ("min_deploy_lower", "tech_year"),
    ("min_deploy_upper", "tech_year"),
    ("deploy_growth", "tech_year"),
]


def build_all_constraints(model, fns):
    """Attach every constraint list in Run.py's exact construction order."""
    gurobi_mapping = {}

    for name, kind in CONSTRAINT_BUILD_ORDER:
        clist = pyo.ConstraintList()
        # setattr(model, name, clist) is the Pyomo idiom for "give this
        # component a name and attach it to the model," the same as writing
        # model.growth_activation_lower = pyo.ConstraintList() by hand for
        # every name in CONSTRAINT_BUILD_ORDER. Constraints need to be
        # attributes of the model object, not just local variables, so Pyomo
        # can find them again when the whole model is handed to the solver.
        setattr(model, name, clist)
        counter = 1
        if kind == "tech_year":
            # fns[name] is one of the constraint-rule functions built by
            # make_functions() in functions_params.py (imported above). Each
            # one takes the model plus the technology and year it applies to
            # and returns a Pyomo expression, something like
            # "model.x[i, t] <= some_limit", or pyo.Constraint.Skip if that
            # particular (i, t) pair has no constraint to add at all.
            for i in model.I:
                for t in model.T:
                    expr = fns[name](model, i, t)
                    if expr is not pyo.Constraint.Skip:
                        clist.add(expr=expr)
                        gurobi_mapping[counter] = (name, (i, t))
                        counter += 1
        else:
            for t in model.T:
                expr = fns[name](model, t)
                if expr is not pyo.Constraint.Skip:
                    clist.add(expr=expr)
                    gurobi_mapping[counter] = (name, t)
                    counter += 1

    return gurobi_mapping


# ---------------------------------------------------------------------------
# Single-run solve
# ---------------------------------------------------------------------------

def run_one(config, scenario, solver, out_dir, total_start):
    """Re-solve one BranchValidation configuration, window by window.

    This is the rolling-horizon loop from the beginner's guide above, made
    concrete. Everything from `model = pyo.ConcreteModel()` down to the
    `solver.solve(model)` call happens once PER WINDOW, inside the `for
    start_year in start_years` loop below: a fresh model is built for each
    slice of years, solved, and then only some of its years are kept before
    moving on to the next window.
    """
    run_id = config["run_id"]
    foresight = config["foresight"]
    decision_period = config["decision_period"]
    max_growth_rate = config["max_growth_rate"]
    min_decline_rate = config["min_decline_rate"]

    print(f"\n{'=' * 70}\n  {run_id}  (F={foresight}, D={decision_period}, "
          f"growth={max_growth_rate}, decline={min_decline_rate})\n{'=' * 70}")

    # process_scenario_data (from clean_data.py) reads Input_final.xlsx,
    # selects the columns for the chosen scenario, and interpolates and
    # scales them into one row per year, 2030 through 2100. This diagnostic
    # treats that function as a trusted, unmodified building block, exactly
    # the way Run.py does.
    df = process_scenario_data(INPUT_FILE, scenario)
    processed_path = f"{out_dir}/{run_id}_Processed_CDR.xlsx"
    df.to_excel(processed_path, index=False)

    # Re-reading the file that was just written is copied from Run.py's own
    # pattern. It looks redundant, since df is already sitting in memory,
    # but it guarantees df_limits is built from exactly what actually landed
    # on disk.
    df_limits = pd.read_excel(processed_path)
    limit_cols = [c for c in df_limits.columns if c.startswith("Limit_")]
    # "Melting" reshapes the wide table (one Limit_<Technology> column per
    # technology) into a long table (one Technology column plus one Limit
    # column), which is the shape extrapolate_missing_years() expects below.
    df_long = df_limits.melt(
        id_vars="Year", value_vars=limit_cols,
        var_name="Technology", value_name="Limit",
    )
    df_long["Technology"] = df_long["Technology"].str.replace("Limit_", "", regex=False)

    years = sorted(df["Year"].tolist())

    results = []
    previous_decision = {i: {} for i in TECHNOLOGIES}
    detailed_costs = []
    infeasible_periods = []
    window_diagnostics = []  # one entry per window: termination status, gap, and solve time -- this diagnostic's whole point

    # The rolling-horizon windows: 2030, 2030 + D, 2030 + 2D, and so on. Each
    # value here is one `start_year` the loop below solves a window for.
    start_years = list(range(min(years), max(years) + 1, decision_period))
    run_start = time.monotonic()
    stopped_early = False
    windows_completed = 0

    for start_year in start_years:
        # Two independent safety valves: RUN_TIME_BUDGET_SECONDS caps how
        # long any single configuration is allowed to run, and
        # TOTAL_TIME_BUDGET_SECONDS caps the whole script across all five
        # configs. Either one tripping stops cleanly and writes up whatever
        # already finished, rather than leaving a silently incomplete run.
        if time.monotonic() - run_start > RUN_TIME_BUDGET_SECONDS:
            print(f"\n⏱️  Per-run budget exceeded -- stopping {run_id} "
                  f"before window starting {start_year}.")
            stopped_early = True
            break
        if time.monotonic() - total_start > TOTAL_TIME_BUDGET_SECONDS:
            print(f"\n⏱️  Total budget exceeded -- stopping {run_id}.")
            stopped_early = True
            break

        # This window covers start_year through start_year + foresight - 1,
        # clipped so it never runs past the model's final year (2100), with
        # a one-year nudge so the very last window ends exactly on 2100
        # instead of stopping one year short at 2099.
        end_year = min(start_year + foresight - 1, max(years))
        if end_year == 2099:
            end_year = 2100
        if end_year == start_year:
            continue

        print(f"\n🔵 {run_id}: optimizing {start_year} - {end_year} 🔵")

        # Params bundles every model input (costs, limits, demand, the
        # growth and decline caps, and previous_decision, meaning whatever
        # earlier windows already committed to) into one object that
        # functions_params.py's constraint-rule functions read from.
        params = Params(
            dataframe=df,
            years=years,
            foresight=foresight,
            decision_period=decision_period,
            discount_rate=DISCOUNT_RATE,
            max_growth_rate=max_growth_rate,
            min_decline_rate=min_decline_rate,
            penalty_cdr=PENALTY_CDR,
            penalty_storage=PENALTY_STORAGE,
            technologies=TECHNOLOGIES,
            storage_based_technologies=STORAGE_BASED_TECHNOLOGIES,
            previous_decision=previous_decision,
        )

        # A fresh, empty Pyomo model for this window only. "Concrete" (as
        # opposed to Pyomo's other style, "Abstract") means the model is
        # built with its actual data already plugged in, rather than as a
        # symbolic template meant to be solved later against different data.
        model = pyo.ConcreteModel()
        # Sets are Pyomo's word for "the index this model is defined over."
        # model.I is the six technologies; model.T is THIS WINDOW's years
        # only, not every year from 2030 to 2100, just start_year..end_year.
        model.I = pyo.Set(initialize=TECHNOLOGIES)
        model.T = pyo.Set(initialize=range(start_year, end_year + 1))

        # Decision variables: the unknowns Gurobi is solving for.
        #   - model.x[i, t]: how many MtCO2/yr of technology i is deployed
        #     in year t. domain=NonNegativeReals means it can be any
        #     non-negative real number, the continuous half of "mixed" in
        #     Mixed-Integer.
        #   - model.excess_storage, model.unmet_cdr: also continuous,
        #     tracking how far the solution overshoots storage capacity or
        #     undershoots demand. These feed the penalty terms in the
        #     objective (see PENALTY_CDR and PENALTY_STORAGE above).
        #   - model.growth_active, model.is_deployed: domain=Binary, so each
        #     can only be exactly 0 or 1. These are "indicator," or
        #     "Big-M," variables: on/off switches the constraint rules use
        #     to turn different behavior on or off (for example, whether the
        #     growth-rate cap applies at all depends on whether deployment
        #     was already meaningfully active the year before). This is the
        #     integer half of Mixed-Integer, and the reason this is a MILP
        #     rather than a plain LP.
        model.x = pyo.Var(model.I, model.T, domain=pyo.NonNegativeReals)
        model.excess_storage = pyo.Var(model.T, domain=pyo.NonNegativeReals)
        model.unmet_cdr = pyo.Var(model.T, domain=pyo.NonNegativeReals)
        model.growth_active = pyo.Var(model.I, model.T, domain=pyo.Binary)
        model.is_deployed = pyo.Var(model.I, model.T, domain=pyo.Binary)

        # make_functions() (functions_params.py) returns a dictionary of
        # rule functions. "total_cost" is the objective: the thing the
        # solver is trying to minimize. sense=pyo.minimize is what makes
        # this a minimization instead of a maximization problem.
        fns = make_functions(params)
        model.obj = pyo.Objective(rule=fns["total_cost"], sense=pyo.minimize)
        # Every other rule in fns becomes a constraint, attached in the
        # fixed order defined by CONSTRAINT_BUILD_ORDER above.
        build_all_constraints(model, fns)

        # === three diagnostic changes vs Run.py, plus the assertion ===
        # A fresh Gurobi log file for this exact window. Gurobi's solver log
        # is a running, human-readable narration of the branch-and-bound
        # search: how the gap is closing, how many nodes have been
        # explored, and, critically, exactly why it eventually stopped.
        # Run.py never turns this on at all.
        window_log = f"{out_dir}/{run_id}_gurobi_{start_year}_{end_year}.log"
        if os.path.exists(window_log):
            os.remove(window_log)  # Gurobi appends; start each window clean.

        solver.options["LogFile"] = window_log          # (1) see the beginner's guide above
        solver.options["MIPGap"] = 1e-4                 # (2) Gurobi's own default, now explicit
        solver.options["IterationLimit"] = 200000       # (3) Run.py's 20,000, raised 10x
        solver.options["OptimalityTol"] = 1e-8          # unchanged from Run.py

        # This is the actual call out to Gurobi: hand it the fully built
        # model and wait for an answer. Everything above this line only
        # described the problem; this line is where it actually gets solved.
        t0 = time.monotonic()
        result = solver.solve(model)
        solve_seconds = time.monotonic() - t0

        # result.solver.termination_condition is Pyomo's normalized version
        # of "why did the solver stop" (see the beginner's guide above).
        # solver._solver_model reaches past Pyomo into the underlying
        # gurobipy Model object, which has Gurobi's own richer attributes,
        # including MIPGap: the final gap size at the moment the solver
        # stopped.
        term_cond = result.solver.termination_condition
        gurobi_model = solver._solver_model
        try:
            final_gap = gurobi_model.MIPGap
        except Exception:
            # MIPGap is only meaningful after a MIP solve that produced at
            # least one solution. If the model turned out infeasible, for
            # example, there is no gap to report, and accessing the
            # attribute raises instead. final_gap stays None in that case.
            final_gap = None

        record = {
            "window": f"{start_year}-{end_year}",
            "termination_condition": str(term_cond),
            "final_gap": final_gap,
            "solve_seconds": round(solve_seconds, 3),
            "log_file": window_log,
        }

        # THE central check this whole file exists to run. Run.py solves
        # every window and moves on without ever looking at term_cond,
        # except for the one special case of infeasible (below). Any other
        # non-optimal status, most plausibly "the iteration limit was hit,"
        # would be accepted just as silently as an optimal one. Here, that
        # gets caught: pyo.TerminationCondition.optimal is the single status
        # meaning "Gurobi proved this is the best possible answer." Anything
        # else fails the assertion, and, unlike a bare assert (which would
        # crash the whole script), the AssertionError is caught, recorded in
        # `record`, and printed, so one bad window does not stop the other
        # windows, or the other four configs, from also being checked.
        try:
            assert term_cond == pyo.TerminationCondition.optimal, (
                f"termination_condition={term_cond}, final_gap={final_gap}"
            )
            record["assertion"] = "PASSED (OPTIMAL)"
        except AssertionError as e:
            record["assertion"] = f"FAILED -- {e}"
            print(f"⚠️  Non-optimal termination in {run_id} "
                  f"window {start_year}-{end_year}: {e}")

        window_diagnostics.append(record)
        windows_completed += 1

        if term_cond == pyo.TerminationCondition.infeasible:
            # Infeasible means no assignment of the variables satisfies
            # every constraint at once, so there is no "best solution" to
            # fall back on at all, unlike a merely non-optimal incumbent.
            # computeIIS() asks Gurobi to identify the smallest set of
            # constraints that are mutually impossible to satisfy (see IIS
            # in the beginner's guide above), and the block below writes
            # that set to a text file, translated back from Gurobi's
            # internal constraint objects into the original Pyomo constraint
            # names and expressions, so it can be read without needing
            # Gurobi open.
            print(f"❌ Infeasibility in {start_year} - {end_year}. Skipping.")
            gurobi_model.computeIIS()
            gurobi_to_pyomo = {
                gcon: pcon
                for pcon, gcon in solver._pyomo_con_to_solver_con_map.items()
            }
            with open(f"{out_dir}/{run_id}_IIS_CDR.txt", "a") as f:
                f.write(f"\n=== Window {start_year}-{end_year} ===\n")
                for c in gurobi_model.getConstrs():
                    if c.IISConstr and c in gurobi_to_pyomo:
                        pcon = gurobi_to_pyomo[c]
                        expr = expression_to_string(pcon.body)
                        lb, ub = pcon.lower, pcon.upper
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

        # commit_year marks the boundary between "this window's decisions
        # become permanent" and "this window only looked this far ahead for
        # context, the next window gets to revise it." When D <= F, the
        # normal rolling case, that boundary is simply D years after the
        # window's start. When D > F, the "Blind" configs, which commit to
        # more years than they can see, the window has no visibility into
        # some of the years it is about to lock in, which is exactly the
        # lock-in behavior those configs are designed to test.
        if decision_period > foresight:
            commit_year = end_year + 1
        else:
            if start_year + decision_period >= 2100:
                commit_year = start_year + decision_period + 1
            else:
                commit_year = start_year + decision_period

        for i in TECHNOLOGIES:
            for t in model.T:
                # pyo.value(...) reads the actual number Gurobi settled on
                # for this variable, after solve(). Before solving, a Pyomo
                # Var only holds a placeholder; pyo.value() is how the
                # solved answer gets pulled back out into ordinary Python.
                # max(0, ...) guards against a solved value that is
                # technically negative by a tiny numerical rounding error.
                # Deployment can never really be negative (domain=
                # NonNegativeReals already enforces that during solving),
                # but floating-point solvers can still hand back something
                # like -1e-13 instead of exactly 0.
                optimized_value = max(0, pyo.value(model.x[i, t]))

                if i not in previous_decision:
                    previous_decision[i] = {}
                if start_year <= t < commit_year:
                    # Only years inside the committed range get written into
                    # previous_decision, which is what the NEXT window's
                    # Params object reads as "already decided, do not
                    # re-litigate this." Years the window solved but did not
                    # commit to, because they were only in view for
                    # lookahead, are discarded here and re-solved fresh by a
                    # later window instead.
                    previous_decision[i][t] = optimized_value

                    if (t, i) not in seen_entries:
                        results.append({
                            "Year": t, "Technology": i,
                            "Optimized Deployment": optimized_value,
                            "Source": "Optimized",
                        })
                        seen_entries.add((t, i))

                    # Converting the penalty variables (excess_storage,
                    # unmet_cdr) and the per-technology cost into dollar
                    # figures for reporting. These are the same quantities
                    # the objective (fns["total_cost"]) is built from,
                    # recomputed here just for the output spreadsheet.
                    penalty_demand_cost = (params.penalty_cdr * pyo.value(model.unmet_cdr[t])) / 1e6
                    penalty_storage_cost = (params.penalty_storage * pyo.value(model.excess_storage[t])) / 1e6
                    total_cost = params.cost.get((i, t), 0) * optimized_value / 1e6

                    detailed_costs.append({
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
                    })

                    if t not in penalty_demand:
                        penalty_demand.append(t)
                    if t not in penalty_estorage:
                        penalty_estorage.append(t)

        # "Gap years": years between what this window committed to and where
        # the NEXT window starts. These only exist for the "Blind" configs,
        # where D > F means the model commits further than it can see, so
        # there is a stretch of years no window has actually solved for by
        # the time the next window begins. Rather than leave them empty,
        # extrapolate_missing_years() (imported from Run.py, unmodified)
        # projects a plausible value forward from the last solved years,
        # subject to the same growth and decline caps as the real model.
        solved_years = sorted(previous_decision[next(iter(TECHNOLOGIES))].keys())
        last_known_year = solved_years[-1]
        next_start = start_year + decision_period
        if next_start == 2100:
            next_start = 2101

        gap_years = list(range(last_known_year + 1, min(next_start, final_year + 1)))
        if gap_years:
            extrapolated = extrapolate_missing_years(
                solved_values=previous_decision,
                technologies=TECHNOLOGIES,
                missing_years=gap_years,
                df_limits=df_long,
                max_growth=max_growth_rate,
                max_decline=min_decline_rate,
            )
            # Three separate passes, matching Run.py exactly rather than
            # merging them. The passes are provably equivalent to a merged
            # version (only detailed_costs feeds last_known_unit_cost, and
            # its append order is the same either way), but this is a
            # bit-identity test -- keeping it diffable against Run.py is
            # worth more than the concision.
            for i in TECHNOLOGIES:
                for y in gap_years:
                    previous_decision[i][y] = extrapolated[i][y]

            for i in TECHNOLOGIES:
                for y in gap_years:
                    results.append({
                        "Year": y, "Technology": i,
                        "Optimized Deployment": extrapolated[i][y],
                        "Source": "Extrapolated",
                    })

            for i in TECHNOLOGIES:
                for y in gap_years:
                    extrap_deployment = extrapolated[i][y]
                    unit_cost = last_known_unit_cost(
                        detailed_costs=detailed_costs, tech=i, year=y
                    )
                    extrap_total_cost = unit_cost * extrap_deployment / 1e6
                    detailed_costs.append({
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
                    })

    # End of the "for start_year in start_years" rolling-horizon loop.
    elapsed = time.monotonic() - run_start

    detailed_df = pd.DataFrame(detailed_costs)
    reproduced = None
    if not detailed_df.empty:
        detailed_df = extrapolate_penalty(
            detailed_df, PENALTY_CDR, PENALTY_STORAGE, STORAGE_BASED_TECHNOLOGIES
        )
        costs_path = f"{out_dir}/{run_id}_Costs_CDR.xlsx"
        detailed_df.to_excel(costs_path, index=False)
        reproduced = summarize_costs_file(costs_path)
    else:
        print(f"⚠️  {run_id}: no windows completed -- nothing to compare.")

    # Roll all the per-window "assertion" results from inside the loop above
    # up into one verdict for the whole run: every window optimal, every
    # window failed, or some mix of the two.
    non_optimal = [w for w in window_diagnostics if w["assertion"] != "PASSED (OPTIMAL)"]
    if non_optimal:
        verdict = "stopped early" if len(non_optimal) == len(window_diagnostics) else "mixed"
    else:
        verdict = "confirmed optimal" if window_diagnostics and not stopped_early else "mixed"

    # The other half of this file's evidence, alongside termination status:
    # does re-solving from scratch reproduce the certified numbers exactly?
    # A run can pass every OPTIMAL assertion and still be worth a second
    # look if this comparison diverges, since that would point at something
    # other than the solver having changed between the certified run and
    # this one, for example a different input file or a code change.
    certified_path = f"./Output/{CERTIFIED_FOLDER}/{run_id}_Costs_CDR.xlsx"
    reproduction = None
    comparison_detail = None
    if reproduced is not None and os.path.exists(certified_path):
        certified = summarize_costs_file(certified_path)
        reproduction, comparison_detail = compare_to_certified(reproduced, certified)
    elif reproduced is not None:
        reproduction = "no certified file found"

    return {
        "run_id": run_id,
        "config": config,
        "termination_verdict": verdict,
        "reproduction_vs_certified": reproduction,
        "windows_completed": windows_completed,
        "stopped_early_on_time_budget": stopped_early,
        "elapsed_seconds": round(elapsed, 1),
        "infeasible_periods": infeasible_periods,
        "window_diagnostics": window_diagnostics,
        "results": reproduced,
        "comparison_detail": comparison_detail,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(only=None):
    """Run every config in CONFIGS, or a subset named in `only`, and report.

    `only` comes from the command line (see `if __name__ == "__main__"` at
    the bottom of this file): passing specific run_id strings after the
    script name restricts the diagnostic to just those configs, useful when
    short on the time budget and only the highest-value targets need
    checking.
    """
    out_dir = f"./Output/{OUTPUT_FOLDER}"
    os.makedirs(out_dir, exist_ok=True)

    with open("scenarios.json", "r") as f:
        scenarios = json.load(f)
    scenario = scenarios[SCENARIO_KEY]

    # SolverFactory("gurobi", solver_io="python") is Pyomo's way of saying
    # "talk to Gurobi through its own Python API (gurobipy) directly,"
    # rather than writing the model out to a file and shelling out to a
    # separate Gurobi executable. This is the one line in the entire file
    # that actually requires Gurobi to be installed and licensed; nothing
    # above this point has touched the solver at all.
    solver = pyo.SolverFactory("gurobi", solver_io="python")

    configs = CONFIGS if not only else [c for c in CONFIGS if c["run_id"] in only]
    if only:
        missing = set(only) - {c["run_id"] for c in CONFIGS}
        if missing:
            print(f"⚠️  Unknown run id(s): {', '.join(sorted(missing))}")
        print(f"Restricted to: {', '.join(c['run_id'] for c in configs)}")

    total_start = time.monotonic()
    # This is where each of the five (or fewer, if restricted) configs
    # actually gets solved, one at a time, by calling run_one() from above.
    run_reports = [run_one(c, scenario, solver, out_dir, total_start) for c in configs]

    git_commit, git_dirty = _get_git_commit_info()
    # The manifest is a machine-readable lab notebook: every setting used,
    # every result, and every per-window diagnostic, written to disk as JSON
    # so this run can be inspected, cited, or checked again later without
    # re-running anything.
    manifest = {
        "run_id": "BranchValidation_TerminationDiagnostic",
        "purpose": (
            "Termination-status diagnostic for the five BranchValidation runs. "
            "Extends the RunC finding (rolling F10/D5, confirmed optimal) to the "
            "configurations that actually produce the cost-of-inflexibility ratios, "
            "which record no termination status and include the largest per-window MILPs."
        ),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "solver": "gurobi",
        "solver_version": ".".join(str(p) for p in solver.version()),
        "input_file": INPUT_FILE,
        "scenario_key": SCENARIO_KEY,
        "scenario": scenario,
        "discount_rate": DISCOUNT_RATE,
        "penalty_cdr": PENALTY_CDR,
        "penalty_storage": PENALTY_STORAGE,
        "diagnostic_changes_vs_RunPy": {
            "1_gurobi_logfile": "enabled, one file per rolling window per run",
            "2_mipgap": "1e-4 (Gurobi default, now set explicitly; Run.py never sets it)",
            "3_iterationlimit": "200000 (Run.py's 20000 raised 10x)",
            "4_termination_assertion": (
                "assert termination_condition == OPTIMAL per window; non-optimal "
                "windows recorded, not suppressed, loop continues"
            ),
        },
        "match_rtol": MATCH_RTOL,
        "run_time_budget_seconds": RUN_TIME_BUDGET_SECONDS,
        "total_time_budget_seconds": TOTAL_TIME_BUDGET_SECONDS,
        "total_elapsed_seconds": round(time.monotonic() - total_start, 1),
        "runs": run_reports,
    }

    manifest_path = f"{out_dir}/BranchValidation_TerminationDiagnostic_run_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n\n{'=' * 78}\n  SUMMARY\n{'=' * 78}")
    print(f"{'run':24s} {'termination':20s} {'vs certified':18s} {'windows':>8s}")
    print("-" * 78)
    for r in run_reports:
        print(f"{r['run_id']:24s} {r['termination_verdict']:20s} "
              f"{str(r['reproduction_vs_certified']):18s} {r['windows_completed']:>8d}")

    # The one check that actually matters for whether the packet's quoted
    # ratios can be trusted: any run that is not both "confirmed optimal"
    # and "identical" to its certified numbers gets called out by name, with
    # the specific field or fields that diverged, rather than left to be
    # noticed, or missed, by reading through the full manifest by hand.
    flagged = [r for r in run_reports
               if r["termination_verdict"] != "confirmed optimal"
               or r["reproduction_vs_certified"] != "identical"]
    print()
    if flagged:
        print("⚠️  NEEDS REVIEW -- do not quote ratios from these runs until resolved:")
        for r in flagged:
            print(f"   - {r['run_id']}: termination={r['termination_verdict']}, "
                  f"reproduction={r['reproduction_vs_certified']}")
            if r["comparison_detail"]:
                for k, v in r["comparison_detail"].items():
                    if not v["match"]:
                        print(f"       {k}: certified={v['certified']} "
                              f"reproduced={v['reproduced']} delta={v['delta']}")
    else:
        print("✅ All runs confirmed optimal and bit-identical to the certified outputs.")
        print("   The cost-of-inflexibility ratios are not solver artifacts.")

    print(f"\nManifest: {manifest_path}")
    return manifest


# The standard Python idiom for "only run this block if the file was
# executed directly, e.g. `python -m
# experiments.branch_validation_termination_diagnostic`, not if it was
# imported by something else." sys.argv is the list of command-line
# arguments; sys.argv[0] is always the script's own name, so sys.argv[1:] is
# everything typed after it, i.e. the optional run_id list from the module
# docstring's usage example at the top of this file. `or None` turns an
# empty list (no extra arguments given) into None, which main()'s
# `only=None` default already treats as "run every config."
if __name__ == "__main__":
    main(only=sys.argv[1:] or None)
