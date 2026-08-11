"""
build_nes_shock.py  —  create the NES 2065 shock input workbook.

WHY: A scenario in scenarios_high.json picks ONE level (one column) per variable
for the whole century, so it cannot represent a mid-horizon switch on its own.
The shock therefore lives in the DATA: we copy Input_final.xlsx to
Input_NES_shock.xlsx and bend the columns the `nes_shock` scenario reads so they
hold FULL values before 2065 and DELAYED values from 2065 on. This is Fernanda's
manual copy-paste method (high row -> moderate row), done in code so it is exact
and reproducible.

Planner story: commit to a DAC-led pathway in 2030 assuming the grid will double
(Full); at 2065 the world reveals it did not (Delayed). The rolling/blind regimes
then carry the pre-2065 build forward into a world where DAC is dear and capped,
producing stranded capacity and unmet demand — the cost-of-inflexibility headline.

The `nes_shock` scenario reads, for DACCS and BECCS: Cost='Low', Limit='High',
Storage='Medium'. So we bend exactly those columns:
  Cost  : *_Low  rows >= 2065  :=  *_High   (cost jumps up)
  Limit : *_High rows >= 2065  :=  *_Low    (build ceiling collapses)
  Storage: 'Medium (tCO2)' rows >= 2065 := 'Low (tCO2)'  (storage tightens)
All other sheets/columns are copied unchanged.

USE THE OUTPUT FILE ONLY WITH `-s nes_shock`. Other scenarios read different
columns and would see an inconsistent mix.
"""

import pandas as pd

IN_FILE   = "Input/Input_final.xlsx"
OUT_FILE  = "Input/Input_NES_shock.xlsx"
SHOCK_YEAR = 2065
TECHS = ["DACCS", "BECCS"]      # only the energy-intensive, storage-using methods

# Load every sheet so we can write them all back untouched except the three we edit.
sheets = pd.read_excel(IN_FILE, sheet_name=None)

cost, limit, storage = sheets["Cost"], sheets["Limit"], sheets["Storage_Capacity"]

post = lambda df: df["Year"] >= SHOCK_YEAR      # boolean mask for shocked years

for tech in TECHS:
    # Cost: the column the scenario reads (_Low) takes the High trajectory from 2065.
    cost.loc[post(cost),  f"{tech}_Low"]  = cost.loc[post(cost),  f"{tech}_High"].values
    # Limit: the column the scenario reads (_High) takes the Low trajectory from 2065.
    limit.loc[post(limit), f"{tech}_High"] = limit.loc[post(limit), f"{tech}_Low"].values

# Storage: the column the scenario reads ('Medium') takes the Low values from 2065.
storage.loc[post(storage), "Medium (tCO2)"] = storage.loc[post(storage), "Low (tCO2)"].values

# Write all sheets back, preserving sheet order and the untouched ones.
with pd.ExcelWriter(OUT_FILE, engine="openpyxl") as xw:
    for name, df in sheets.items():
        df.to_excel(xw, sheet_name=name, index=False)

# Quick proof the step landed: DACCS read-cost just before vs at the shock.
d = sheets["Cost"]
b = d.loc[d["Year"] == SHOCK_YEAR - 1, "DACCS_Low"].iloc[0]
a = d.loc[d["Year"] == SHOCK_YEAR,     "DACCS_Low"].iloc[0]
print(f"Wrote {OUT_FILE}")
print(f"  DACCS read-cost (DACCS_Low): {b:.1f} at {SHOCK_YEAR-1}  ->  {a:.1f} at {SHOCK_YEAR}  (should jump up)")
print("  Run with:  python Run.py -i Input_NES_shock.xlsx -s nes_shock -o nes_shock")
