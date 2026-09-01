"""
experiments/fernanda_cow_baselines.py

Phase 2 of Workstream I ("Claude Code Prompt -- Fernanda Replication
(Workstream I).md"): three perfect-conditions (COW) baseline runs against
Fernanda's shipped *_cow.xlsx workbooks (Phase 0), one per scenario.

Read-only on the model: does not modify Run.py, functions_params.py,
clean_data.py, or scenarios.json. Requires a Gurobi license to execute.

ASSUMPTIONS FLAGGED
1. foresight / decision_period = 70, not 71. The execution plan's section 1
   states perfect-conditions runs use "foresight 71, decision period 71,
   matching the existing certified PF_baseline." That is internally
   inconsistent: PF_baseline's own run_manifest.json
   (Output/BranchValidation/PF_baseline_run_manifest.json) records
   foresight=70, decision_period=70, not 71. Followed the plan's stated
   GOAL (match PF_baseline exactly, so the Phase 2 comparison against it is
   apples-to-apples) over the mistyped number. Confirmed this makes no
   practical difference: with years 2030-2100, foresight=70 already
   produces a single window spanning the full horizon, because Run.py's
   own end_year==2099 -> 2100 nudge extends the window to 2100 regardless
   (see Run.py's main loop). 70 and 71 are the same window here.
2. Not routed through Run.py's --perfect-foresight CLI flag. That flag
   forces foresight=decision_period=71 AND removes the inertia machinery
   entirely (growth_active / is_deployed binaries and their constraints),
   producing a pure LP -- see the flag's own docstring in Run.py. The
   certified PF_baseline was NOT built that way: it is a normal MILP
   (binaries present) with growth/decline caps set so extreme (1000 /
   0.0001) that they never bind. For this script's comparison against
   PF_baseline to be meaningful, it needed to replicate PF_baseline's
   actual construction, not the CLI flag's different one. run() is called
   directly with the same parameters PF_baseline's manifest records,
   exactly as experiments/branch_validation_termination_diagnostic.py
   already does for the same run_id.
3. Scenario key. All three runs use scenario "mod" from scenarios.json,
   per the execution plan's own table (the scenario differences between
   Mod / Mod_High / Mod_Low live entirely in which input workbook is
   loaded, not in a different scenario key).

Output written to ./Output/Cow/ (created by this script's caller before
running; Run.py does not create output folders).

Run from the repo root: python -m experiments.fernanda_cow_baselines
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

# Perfect-conditions parameters, matching PF_baseline's actual manifest
# (see ASSUMPTIONS FLAGGED item 1 above), not the plan's mistyped "71".
FORESIGHT = 70
DECISION_PERIOD = 70
MAX_GROWTH_RATE = 1000
MIN_DECLINE_RATE = 0.0001

OUTPUT_FOLDER = "Cow"

RUNS = [
    dict(run_id="FRep_Cow_mod", file_path="./Input/Input_mod_cow.xlsx", output="mod"),
    dict(run_id="FRep_Cow_mod_high", file_path="./Input/Input_mod_high_cow.xlsx", output="mod_high"),
    dict(run_id="FRep_Cow_mod_low", file_path="./Input/Input_mod_low_cow.xlsx", output="mod_low"),
]

SCENARIO_KEY = "mod"


def main():
    import json

    with open("scenarios.json", "r") as f:
        scenarios = json.load(f)
    scenario = scenarios[SCENARIO_KEY]

    for cfg in RUNS:
        print(f"\n{'=' * 70}\n  {cfg['run_id']}  (input={cfg['file_path']})\n{'=' * 70}")
        run(
            file_path=cfg["file_path"],
            scenario=scenario,
            technologies=TECHNOLOGIES,
            storage_based_technologies=STORAGE_BASED_TECHNOLOGIES,
            foresight=FORESIGHT,
            decision_period=DECISION_PERIOD,
            discount_rate=DISCOUNT_RATE,
            max_growth_rate=MAX_GROWTH_RATE,
            min_decline_rate=MIN_DECLINE_RATE,
            penalty_cdr=PENALTY_CDR,
            penalty_storage=PENALTY_STORAGE,
            technology_colors=TECHNOLOGY_COLORS,
            custom_order=CUSTOM_ORDER,
            output=cfg["output"],
            output_folder=OUTPUT_FOLDER,
        )
        print(f"  -> wrote ./Output/{OUTPUT_FOLDER}/{cfg['output']}_*")


if __name__ == "__main__":
    main()
