"""
experiments/fernanda_shock_representative.py

Phase 3 of Workstream I ("Claude Code Prompt -- Fernanda Replication
(Workstream I).md"): the four representative configs (F25D10 and F10D25,
each at I10 and I2 inertia) run against both of Fernanda's shipped static
shock workbooks (Mod_High = upward, Mod_Low = downward), 8 runs total, so
there is a checkable early result before Phase 4's full 324-run sweep.

Read-only on the model: does not modify Run.py, functions_params.py,
clean_data.py, or scenarios.json. Requires a Gurobi license to execute.

Deliberately NOT using Run.py's --shock-year / --shock-scenario flags.
Fernanda's shock lives in the DATA (the workbook itself has post-2065
values baked in, exposed to any window whose horizon crosses 2065); the
repo's flag instead withholds post-2065 data from windows that start
before the shock year. Both are legitimate models of a demand shock (ours
arguably the better model of an *unanticipated* one), but only her static
workbook reproduces what actually produced her figures, which is the
point of this phase. So: scenario "mod" (unmodified) applied to the
already-shocked input file, no shock flags at all.

ASSUMPTIONS FLAGGED
1. Run IDs follow the execution plan's section 1 naming convention:
   FRep_<Scenario>_I<inertia><Pathway>, e.g. FRep_Mod_High_I10F25D10.
   Artifact filenames instead follow Fernanda's own convention
   (I{i}F{f}D{d}) so her unmodified figure scripts can read this folder
   directly -- the run card must state this filename/Run-ID mapping
   explicitly, per the plan.
2. Output folders (Output/Mod_High_5/, Output/Mod_Low_5/) are created by
   this script's caller before running, since Run.py does not create its
   own output folders.

Run from the repo root: python -m experiments.fernanda_shock_representative
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Run import run

TECHNOLOGIES = ["DACCS", "BECCS", "OAE", "AR", "EW", "BC"]
STORAGE_BASED_TECHNOLOGIES = ["DACCS", "BECCS"]

TECHNOLOGY_COLORS = {
    "DACCS": "maroon",
    "BECCS": "darkgreen",
    "OAE": "cornflowerblue",
    "BC": "purple",
    "AR": "limegreen",
    "EW": "slategray",
}
CUSTOM_ORDER = ["AR", "BC", "EW", "BECCS", "OAE", "DACCS"]

DISCOUNT_RATE = 0.05
PENALTY_CDR = 500_000_000
PENALTY_STORAGE = 500_000_000
SCENARIO_KEY = "mod"

# Inertia mapping, per the execution plan section 1, following the repo's
# own min_decline_rate = 2 - max_growth_rate convention (main.py).
INERTIA = {
    10: dict(max_growth_rate=1.1, min_decline_rate=0.9),
    2: dict(max_growth_rate=1.025, min_decline_rate=0.975),
}

# (foresight, decision_period) pairs for the two representative approaches.
PATHWAYS = {
    "F25D10": dict(foresight=25, decision_period=10),  # Rolling Horizon (F > D)
    "F10D25": dict(foresight=10, decision_period=25),  # Blind (F < D)
}

SCENARIOS = {
    "Mod_High": dict(input_file="./Input/Input_mod_high.xlsx", output_folder="Mod_High_5"),
    "Mod_Low": dict(input_file="./Input/Input_mod_low.xlsx", output_folder="Mod_Low_5"),
}


def build_runs():
    runs = []
    for scenario_name, s in SCENARIOS.items():
        for pathway_name, p in PATHWAYS.items():
            for inertia_code, g in INERTIA.items():
                output = f"I{inertia_code}{pathway_name}"
                runs.append(dict(
                    run_id=f"FRep_{scenario_name}_I{inertia_code}{pathway_name}",
                    file_path=s["input_file"],
                    output_folder=s["output_folder"],
                    output=output,
                    foresight=p["foresight"],
                    decision_period=p["decision_period"],
                    max_growth_rate=g["max_growth_rate"],
                    min_decline_rate=g["min_decline_rate"],
                ))
    return runs


RUNS = build_runs()


def main():
    import json

    with open("scenarios.json", "r") as f:
        scenarios = json.load(f)
    scenario = scenarios[SCENARIO_KEY]

    for cfg in RUNS:
        print(f"\n{'=' * 70}\n  {cfg['run_id']}  (F={cfg['foresight']}, D={cfg['decision_period']}, "
              f"growth={cfg['max_growth_rate']}, input={cfg['file_path']})\n{'=' * 70}")
        run(
            file_path=cfg["file_path"],
            scenario=scenario,
            technologies=TECHNOLOGIES,
            storage_based_technologies=STORAGE_BASED_TECHNOLOGIES,
            foresight=cfg["foresight"],
            decision_period=cfg["decision_period"],
            discount_rate=DISCOUNT_RATE,
            max_growth_rate=cfg["max_growth_rate"],
            min_decline_rate=cfg["min_decline_rate"],
            penalty_cdr=PENALTY_CDR,
            penalty_storage=PENALTY_STORAGE,
            technology_colors=TECHNOLOGY_COLORS,
            custom_order=CUSTOM_ORDER,
            output=cfg["output"],
            output_folder=cfg["output_folder"],
        )
        print(f"  -> wrote ./Output/{cfg['output_folder']}/{cfg['output']}_*  (Run ID: {cfg['run_id']})")


if __name__ == "__main__":
    main()
