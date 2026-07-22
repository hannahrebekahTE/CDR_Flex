"""
experiments/subsidy_experiment.py

Reconstructs the RunA/B/C subsidy-comparison harness described in the vault
note "CDR-Flex Subsidy Test Results -- 2026-06-30.md". This is the
version-controlled equivalent of the ad hoc test script that produced
Output/SubsidyTest/RunA_*, RunB_*, RunC_* on 2026-06-30.

Read-only on the model: does not modify Input_final.xlsx, functions_params.py,
Run.py, or the scenarios files. Requires a Gurobi license to actually execute,
same as Run.py.

ASSUMPTIONS FLAGGED
The 2026-06-30 note does not fully specify every value below as a single
explicit statement. Each flagged item is called out at its site and repeated
here:

  1. RunA's input file. The note's Task 1 file-integrity checks only cover
     the two subsidy files, not Input_final.xlsx, and the F-Model Run Tracker
     lists RunA's exact input filename as an open "[confirm]" item. This
     script assumes Input_final.xlsx, on the strength of clean_data.py's own
     docstring ("the Subsidy sheet is included but all values are zero...
     deliberate placeholder") and the tracker's characterization of RunA as
     the no-subsidy baseline. Not verified against the original run.

  2. subsidy_level="Medium" for RunB/RunC. The note never states this as a
     single line, but it is the only level consistent with its own checks:
     Task 1 confirms the _Low and _High subsidy columns are zero in both
     fixed input files, and only _Medium carries the real (nonzero)
     constant/sunset schedule. scenarios_high.json's "high" block maps
     demand=High to Subsidy=High by default (all zero), so build_scenario
     must override it to "Medium" for any subsidy to reach the optimizer at
     all -- otherwise Run B/C could not have produced the nonzero subsidy
     savings the note reports. Inferred, not stated.

  3. min_decline_rate. The note states max_growth_rate=1.1 but never states a
     decline-rate cap. main.py's own foresight/growth sweep sets
     min_decline_rate = 2 - max_growth_rate; this script follows that same
     repo convention (0.9) since no other value is documented anywhere. The
     Run Tracker's RunA card flags this exact parameter as
     "[confirm min_decline_rate]" -- treat it as unconfirmed here too.

  4. output_folder="SubsidyTest". The note doesn't name a folder; this script
     targets Output/SubsidyTest to match where RunA/B/C_*.xlsx already live,
     so a verification re-run would land next to the originals. Run.py does
     not create its output folder, so Output/SubsidyTest/ must already exist
     before running this script.

Everything else below (technologies, storage-based technologies, discount
rate, penalties, foresight, decision period) is copied directly from the
note or from main.py's own constants, not assumed.
"""

import json
import logging as logger

from Run import run

logger.basicConfig(level=logger.INFO, filename="subsidy_experiment.log")

# === Constants -- copied verbatim from main.py (same repo, same run) ===
TECHNOLOGIES = ["DACCS", "BECCS", "OAE", "AR", "EW", "BC"]
STORAGE_BASED_TECHNOLOGIES = ["DACCS", "BECCS"]
DISCOUNT_RATE = 0.05  # per the note: discount_rate=0.05
PENALTY_CDR = 500_000_000  # $/MtCO2, per the note: "$500M/MtCO2"
PENALTY_STORAGE = 500_000_000  # $/MtCO2, per the note: "$500M/MtCO2"

TECHNOLOGY_COLORS = {
    "DACCS": "maroon",
    "BECCS": "darkgreen",
    "OAE": "cornflowerblue",
    "BC": "purple",
    "AR": "limegreen",
    "EW": "slategray",
}
CUSTOM_ORDER = ["AR", "BC", "EW", "BECCS", "OAE", "DACCS"]

FORESIGHT = 10  # per the note: foresight=10
DECISION_PERIOD = 5  # per the note: decision_period=5
MAX_GROWTH_RATE = 1.1  # per the note: max_growth_rate=1.1
MIN_DECLINE_RATE = 2 - MAX_GROWTH_RATE  # ASSUMED -- see module docstring item 3

OUTPUT_FOLDER = "SubsidyTest"  # ASSUMED -- see module docstring item 4


def build_scenario(demand_level, subsidy_level, scenarios, technologies):
    """Override subsidy level independently of demand scenario.

    Copied verbatim from the 2026-06-30 note (Task 3). Documented there as a
    test-script-only fix for the scenario coupling bug: scenarios_high.json
    locks each demand level to a same-named subsidy level, and the High and
    Low subsidy columns are all zero in the subsidy input files, so without
    this override no subsidy scenario could ever activate under demand=High.
    """
    s = dict(scenarios[demand_level])
    s["Subsidy"] = {tech: subsidy_level for tech in technologies}
    return s


def run_all():
    with open("scenarios_high.json", "r") as f:
        scenarios = json.load(f)

    runs = [
        dict(
            name="RunA_NoSubsidy",
            file_path="./Input/Input_final.xlsx",  # ASSUMED -- see item 1
            scenario=scenarios["high"],
        ),
        dict(
            name="RunB_ITC_Constant",
            file_path="./Input/Input_subsidy_constant_fixed.xlsx",
            scenario=build_scenario("high", "Medium", scenarios, TECHNOLOGIES),  # ASSUMED -- see item 2
        ),
        dict(
            name="RunC_ITC_Sunset",
            file_path="./Input/Input_subsidy_sunset_fixed.xlsx",
            scenario=build_scenario("high", "Medium", scenarios, TECHNOLOGIES),  # ASSUMED -- see item 2
        ),
    ]

    for cfg in runs:
        logger.info(f"Starting {cfg['name']}")
        run(
            file_path=cfg["file_path"],
            scenario=cfg["scenario"],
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
            output=cfg["name"],
            output_folder=OUTPUT_FOLDER,
        )


if __name__ == "__main__":
    # Requires Output/SubsidyTest/ to already exist (Run.py does not create
    # its output folder) and a Gurobi license.
    run_all()
