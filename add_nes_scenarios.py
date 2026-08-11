"""
add_nes_scenarios.py  —  register the NES delivery scenarios in CDR_Flex.

WHY: Run.py and main.py both load `scenarios_high.json` (not scenarios.json),
so new scenarios must be added THERE to be runnable. This script adds four keys
idempotently and writes a .bak backup first. Re-running it is safe.

The four scenarios model how the national electricity grid buildout
("Powering Canada Strong") lands, expressed only through the levers the grid
actually drives for the energy-intensive methods (DACCS, BECCS): their COST and
their deployment LIMIT, plus national STORAGE under the worst case.

Everything else is held at the "mod" baseline (Medium demand, the other four
methods at Medium cost / High limit, Medium subsidy) so the ONLY thing varying
is grid-driven, and any shift toward land-based CDR emerges from the model
rather than being imposed.
"""

import json, shutil, os

# Six methods, in the model's own naming. BC = biochar (not British Columbia).
ALL = ["DACCS", "BECCS", "OAE", "AR", "BC", "EW"]
ENERGY_INTENSIVE = ["DACCS", "BECCS"]          # the methods the clean grid gates
LAND_BASED_REST = ["OAE", "AR", "BC", "EW"]    # held at baseline so reallocation is endogenous


def per_tech(level_for_ei, level_for_rest):
    """Build a {tech: level} dict: one level for DACCS/BECCS, another for the rest."""
    d = {t: level_for_ei for t in ENERGY_INTENSIVE}
    d.update({t: level_for_rest for t in LAND_BASED_REST})
    return d


# --- The NES delivery axis -------------------------------------------------
# Reading the table: only DACCS/BECCS Cost and Limit move across states
# (plus Storage under Delayed). Higher Cost + lower Limit = a grid that under-
# delivers clean power, so energy-intensive removal is dearer and capped.

NES = {
    # FULL: grid roughly doubles on schedule -> cheap, abundant clean power.
    "nes_full": {
        "CDR_Demand": "Medium",
        "Storage_Capacity": "Medium",
        "Cost":    per_tech("Low",    "Medium"),   # DAC/BECCS cheapest
        "Limit":   per_tech("High",   "High"),     # no build ceiling bite
        "Subsidy": per_tech("Medium", "Medium"),
    },
    # PARTIAL: buildout lags; data centres/EVs claim clean electrons first.
    "nes_partial": {
        "CDR_Demand": "Medium",
        "Storage_Capacity": "Medium",
        "Cost":    per_tech("Medium", "Medium"),   # DAC/BECCS mid cost
        "Limit":   per_tech("Medium", "High"),     # DAC/BECCS scale capped
        "Subsidy": per_tech("Medium", "Medium"),
    },
    # DELAYED: buildout stalls / grid leans on gas+offsets; little spare clean power.
    "nes_delayed": {
        "CDR_Demand": "Medium",
        "Storage_Capacity": "Low",                 # under-built CO2 transport too
        "Cost":    per_tech("High",   "Medium"),   # DAC/BECCS dearest
        "Limit":   per_tech("Low",    "High"),     # DAC/BECCS scaling blocked
        "Subsidy": per_tech("Medium", "Medium"),
    },
    # SHOCK: reads the FULL levels; the shocked input workbook (build_nes_shock.py)
    # bends those columns from Full to Delayed at 2065. Use ONLY with Input_NES_shock.xlsx.
    "nes_shock": {
        "CDR_Demand": "Medium",
        "Storage_Capacity": "Medium",              # 'Medium (tCO2)' column is bent to Low post-2065
        "Cost":    per_tech("Low",    "Medium"),   # '*_Low' cost columns bent up post-2065
        "Limit":   per_tech("High",   "High"),     # '*_High' limit columns bent down post-2065
        "Subsidy": per_tech("Medium", "Medium"),
    },
}


def merge_into(path):
    if not os.path.exists(path):
        print(f"  skip (not found): {path}")
        return
    shutil.copy(path, path + ".bak")              # reversible
    with open(path) as f:
        data = json.load(f)
    data.update(NES)                              # add/overwrite the four NES keys only
    with open(path, "w") as f:
        json.dump(data, f, indent=4)
    print(f"  updated {path}  (+{len(NES)} scenarios; backup at {os.path.basename(path)}.bak)")


if __name__ == "__main__":
    # scenarios_high.json is the file the code reads; scenarios.json kept in sync for clarity.
    for p in ["scenarios_high.json", "scenarios.json"]:
        merge_into(p)
    print("Done. New scenarios: " + ", ".join(NES))
