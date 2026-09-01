"""
experiments/fernanda_sweep_compare.py

Phase 4 step 6 of Workstream I: compares our full 324-run sweep's
collapsed table (Output/FernandaReplication/results_annual.csv, produced
by the copy of Fernanda's own annual_csv.py in this folder) against her
shipped one (experiments/reference/results_annual.csv), cell by cell.

Read-only. Does not modify any workbook, run.py, or any input file, and
does not solve anything.

Reports, per the execution plan's Phase 4 step 6 and its two "Added
after" notes:
  1. Per-cell ratio differences, worst offenders named.
  2. Family means (Rolling Horizon / Myopic / Blind) at each inertia
     level and scenario.
  3. The four acceptance targets from the thesis.
  4. The boundary-window cost-share correlation check: for every cell,
     what fraction of its total cost falls in a window whose foresight
     was truncated by the 2100 horizon (the Phase 1 leading candidate for
     the Rolling discrepancy), and whether that fraction correlates with
     divergence from her value at three levels: within-scenario, within-
     inertia-across-scenarios, and pooled across everything.

Run from the repo root: python -m experiments.fernanda_sweep_compare
"""

import pandas as pd
import numpy as np

OUR_CSV = "Output/FernandaReplication/results_annual.csv"
HER_CSV = "experiments/reference/results_annual.csv"


def window_structure(foresight, decision_period, years=range(2030, 2101)):
    """Per-window foresight span, replicating Run.py's own window/commit_year
    arithmetic exactly (see fernanda_metric_check.py's identical helper,
    reused here as a plain re-derivation since importing across the two
    scripts would create an odd dependency for a one-function helper).
    Returns a list of (start, end, foresight_span, committed_years)."""
    years = list(years)
    start_years = list(range(min(years), max(years) + 1, decision_period))
    windows = []
    for start in start_years:
        end = min(start + foresight - 1, max(years))
        if end == 2099:
            end = 2100
        if end == start:
            continue
        if decision_period > foresight:
            commit_year = end + 1
        else:
            commit_year = start + decision_period + 1 if start + decision_period >= 2100 else start + decision_period
        committed = list(range(start, min(commit_year, max(years) + 1)))
        windows.append(dict(start=start, end=end, foresight_span=end - start + 1, committed=committed))
    return windows


def truncated_years(foresight, decision_period):
    """Years committed by a window whose foresight_span < foresight (i.e.
    truncated by the 2100 horizon boundary)."""
    years = set()
    for w in window_structure(foresight, decision_period):
        if w["foresight_span"] < foresight:
            years.update(w["committed"])
    return years


def cell_ratio(df, scenario, pathway, inertia):
    sub = df[(df["Scenario"] == scenario) & (df["Pathway"] == pathway) & (df["Inertia"] == inertia)]
    if sub.empty:
        return None
    cow_cost = (sub["Total Cost"] / sub["Cost Deviation"]).sum()
    cow_dep = (sub["Total Deployment"] / sub["Deployment Deviation"]).sum()
    ratio = sub["Total Cost"].sum() / cow_cost
    dep_ratio = sub["Total Deployment"].sum() / cow_dep
    return ratio, dep_ratio


def boundary_cost_fraction(df, scenario, pathway, inertia, foresight, decision_period):
    sub = df[(df["Scenario"] == scenario) & (df["Pathway"] == pathway) & (df["Inertia"] == inertia)]
    trunc_years = truncated_years(foresight, decision_period)
    total = sub["Total Cost"].sum()
    if total == 0:
        return 0.0
    boundary = sub.loc[sub["Year"].isin(trunc_years), "Total Cost"].sum()
    return boundary / total


def main():
    our = pd.read_csv(OUR_CSV)
    her = pd.read_csv(HER_CSV)

    cells = our[["Scenario", "Pathway", "Inertia", "F", "D", "Approach"]].drop_duplicates()
    print(f"{len(cells)} cells to compare (should be 324).")

    rows = []
    for _, c in cells.iterrows():
        our_r = cell_ratio(our, c["Scenario"], c["Pathway"], c["Inertia"])
        her_r = cell_ratio(her, c["Scenario"], c["Pathway"], c["Inertia"])
        if our_r is None or her_r is None:
            continue
        our_ratio, our_dep = our_r
        her_ratio, her_dep = her_r
        boundary_frac = boundary_cost_fraction(our, c["Scenario"], c["Pathway"], c["Inertia"], c["F"], c["D"])
        rows.append(dict(
            Scenario=c["Scenario"], Pathway=c["Pathway"], Inertia=c["Inertia"], Approach=c["Approach"],
            F=c["F"], D=c["D"],
            our_ratio=our_ratio, her_ratio=her_ratio,
            diff_pct=100 * (our_ratio / her_ratio - 1) if her_ratio else np.nan,
            our_dep=our_dep, her_dep=her_dep,
            boundary_cost_fraction=boundary_frac,
        ))

    comp = pd.DataFrame(rows)
    comp.to_csv("Output/FernandaReplication/sweep_comparison.csv", index=False)
    print(f"Saved Output/FernandaReplication/sweep_comparison.csv ({len(comp)} rows)")

    # 1. Worst offenders
    comp["abs_diff_pct"] = comp["diff_pct"].abs()
    print("\n=== Worst 10 cells by |diff%| ===")
    print(comp.sort_values("abs_diff_pct", ascending=False).head(10)[
        ["Scenario", "Pathway", "Inertia", "Approach", "diff_pct", "boundary_cost_fraction"]
    ].to_string(index=False))

    print("\n=== Diff% distribution by Approach ===")
    print(comp.groupby("Approach")["diff_pct"].agg(["mean", "std", "min", "max", "count"]).round(3))

    # 2. Family means
    print("\n=== Family means (our vs her ratio) by Scenario x Inertia x Approach ===")
    fam = comp.groupby(["Scenario", "Inertia", "Approach"]).agg(
        our_mean=("our_ratio", "mean"), her_mean=("her_ratio", "mean"), n=("our_ratio", "count")
    ).round(4)
    fam["diff_pct"] = (100 * (fam["our_mean"] / fam["her_mean"] - 1)).round(2)
    print(fam.to_string())

    # 3. Acceptance targets
    print("\n=== Acceptance targets ===")
    targets = [
        ("Mod, I10, best cell (F30D5 Rolling)", comp.query("Scenario=='Mod' and Inertia==10 and Pathway=='F30D5'")["our_ratio"], 1.055),
        ("Mod, I2, worst cell (F5D30 Blind)", comp.query("Scenario=='Mod' and Inertia==2 and Pathway=='F5D30'")["our_ratio"], 5.153),
        ("Mod, I2, Rolling Horizon mean", comp.query("Scenario=='Mod' and Inertia==2 and Approach=='Rolling Horizon'")["our_ratio"].mean(), 2.28),
        ("Mod, I2, Myopic mean", comp.query("Scenario=='Mod' and Inertia==2 and Approach=='Myopic'")["our_ratio"].mean(), 3.31),
        ("Mod, I2, Blind mean", comp.query("Scenario=='Mod' and Inertia==2 and Approach=='Blind'")["our_ratio"].mean(), 4.03),
        ("Mod_Low, I2, Rolling Horizon mean", comp.query("Scenario=='Mod_Low' and Inertia==2 and Approach=='Rolling Horizon'")["our_ratio"].mean(), 4.03),
        ("Mod_Low, I2, Myopic mean", comp.query("Scenario=='Mod_Low' and Inertia==2 and Approach=='Myopic'")["our_ratio"].mean(), 4.28),
        ("Mod_Low, I2, Blind mean", comp.query("Scenario=='Mod_Low' and Inertia==2 and Approach=='Blind'")["our_ratio"].mean(), 5.32),
    ]
    for label, val, target in targets:
        v = val.iloc[0] if hasattr(val, "iloc") else val
        diff = 100 * (v / target - 1)
        flag = "  <-- >5% off" if abs(diff) > 5 else ""
        print(f"  {label:<40} ours={v:.3f}x  target={target}x  diff={diff:+.2f}%{flag}")

    # 4. Boundary-window correlation, at three levels
    print("\n=== Boundary-window cost-share correlation with |diff%| ===")
    rolling = comp[comp["Approach"] == "Rolling Horizon"]

    def corr(sub, label):
        if len(sub) < 3 or sub["boundary_cost_fraction"].std() == 0:
            print(f"  {label:<45} n={len(sub):<4} correlation undefined (insufficient variance)")
            return
        r = sub["boundary_cost_fraction"].corr(sub["abs_diff_pct"])
        print(f"  {label:<45} n={len(sub):<4} r={r:.3f}")

    corr(rolling, "Pooled, all Rolling Horizon cells")
    for scenario in sorted(rolling["Scenario"].unique()):
        corr(rolling[rolling["Scenario"] == scenario], f"Within-scenario: {scenario}")
    for inertia in sorted(rolling["Inertia"].unique()):
        corr(rolling[rolling["Inertia"] == inertia], f"Within-inertia-across-scenarios: I{inertia}")

    print("\nDone. Full per-cell table: Output/FernandaReplication/sweep_comparison.csv")


if __name__ == "__main__":
    main()
