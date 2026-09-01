import glob
import re
import pandas as pd

# ── Config ────────────────────────────────────────────────────────────────────
SCENARIOS = {
    "Mod": {
        "folder":   "../Output/Mod_5/",
        "cow_path": "../Output/Cow/mod_Costs_CDR.xlsx",
    },
    "Mod_High": {
        "folder":   "../Output/Mod_High_5/",
        "cow_path": "../Output/Cow/mod_high_Costs_CDR.xlsx",
    },
    "Mod_Low": {
        "folder":   "../Output/Mod_Low_5/",
        "cow_path": "../Output/Cow/mod_low_Costs_CDR.xlsx",
    },
}

COL_YEAR        = "Year"
COL_TECH        = "Technology"
COL_CDR         = "Optimized Deployment (MtCO₂)"
COL_COST        = "Total Cost ($M)"
COL_PEN_DEMAND  = "Penalty Demand"
COL_PEN_STORAGE = "Penalty Storage"

OUTPUT_FILE = "results_annual.csv"
# ─────────────────────────────────────────────────────────────────────────────


def load_annual(path: str) -> pd.DataFrame:
    """
    Load one Excel file and return annual totals (summed across technologies).
    Cost = Total Cost + Penalty Demand + Penalty Storage.
    Returns a DataFrame with columns: Year, deployment, cost.
    """
    df = pd.read_excel(path)
    df["cost"] = df[COL_COST] + df[COL_PEN_DEMAND] + df[COL_PEN_STORAGE]
    return (
        df.groupby(COL_YEAR, as_index=False)
          .agg(deployment=(COL_CDR, "sum"), cost=("cost", "sum"))
          .rename(columns={COL_YEAR: "Year"})
    )


def process_scenario(scenario_name: str, folder: str, cow_path: str) -> pd.DataFrame:
    """
    For every I{i}F{f}D{d}_Costs_CDR*.xlsx file in *folder*, produce one row
    per Year with annual totals and normalized deviations vs the COW reference.
    """
    # ── COW reference: annual totals ─────────────────────────────────────────
    cow = load_annual(cow_path)
    cow = cow.rename(columns={"deployment": "cow_deployment", "cost": "cow_cost"})
    print(f"  [{scenario_name}] COW loaded — {len(cow)} years")

    # ── Iterate pathway files ─────────────────────────────────────────────────
    chunks = []
    for filepath in sorted(glob.glob(folder + "*.xlsx")):
        m = re.search(r"I(\d+)F(\d+)D(\d+)_Costs_CDR", filepath)
        if not m:
            continue

        inertia   = int(m.group(1))
        foresight = int(m.group(2))
        decision  = int(m.group(3))

        pathway  = f"F{foresight}D{decision}"
        fd_diff  = foresight - decision
        approach = (
            "Rolling Horizon" if fd_diff > 0
            else "Myopic"     if fd_diff == 0
            else "Blind"
        )

        annual = load_annual(filepath)

        # ── Join against COW on Year ──────────────────────────────────────────
        merged = annual.merge(cow, on="Year", how="left")

        # Normalized deviations: pathway / COW  (1.0 = perfect foresight)
        merged["Deployment Deviation"] = merged["deployment"] / merged["cow_deployment"]
        merged["Cost Deviation"]       = merged["cost"]       / merged["cow_cost"]

        # Attach metadata
        merged["Scenario"] = scenario_name
        merged["Pathway"]  = pathway
        merged["Inertia"]  = inertia
        merged["F"]        = foresight
        merged["D"]        = decision
        merged["Approach"] = approach

        chunks.append(merged)
        print(f"    {pathway}  I={inertia}  ({approach})  → {len(merged)} rows")

    if not chunks:
        raise ValueError(f"No matching files found in {folder!r}.")

    return pd.concat(chunks, ignore_index=True)


def main():
    all_dfs = []
    for scenario_name, cfg in SCENARIOS.items():
        print(f"\nProcessing: {scenario_name}")
        df = process_scenario(scenario_name, cfg["folder"], cfg["cow_path"])
        all_dfs.append(df)

    combined = pd.concat(all_dfs, ignore_index=True)

    # ── Rename and select final columns ───────────────────────────────────────
    combined = combined.rename(columns={
        "deployment": "Total Deployment",
        "cost":       "Total Cost",
    })

    out_cols = [
        "Year", "Scenario", "Pathway", "Inertia", "Approach", "F", "D",
        "Total Cost", "Total Deployment",
        "Deployment Deviation", "Cost Deviation",
    ]
    combined = (
        combined[out_cols]
        .sort_values(["Scenario", "Pathway", "Year"])
        .reset_index(drop=True)
    )

    combined.to_csv(OUTPUT_FILE, index=False)
    print(f"\n✓ Saved '{OUTPUT_FILE}' — {len(combined):,} rows × {len(out_cols)} columns")


if __name__ == "__main__":
    main()