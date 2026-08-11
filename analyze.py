"""
analyze.py — gamma normalization and cost-uplift analysis for CDR_Flex runs.

Basis of the input columns (confirmed by reading Run.py's detailed_costs.append
calls, both the "Optimized" branch inside the solve loop and the "Extrapolated"
branch after it): "Total Cost ($M)" is params.cost[i, t] * deployment[i, t] / 1e6
for optimized years, or last_known_unit_cost(...) * deployment / 1e6 for
extrapolated years. Neither path applies discount_rate anywhere, so every row
is an UNDISCOUNTED nominal cost in the year it is incurred. This is different
from the discounted objective functions_params.total_cost() uses internally to
solve each window (which discounts to that window's own first year, base_year
= min(model.T)) - that discounted value is only used by the solver and is
never written to the output file.

Because a rolling-horizon run's later windows discount internally to their own
(later) first year while the PF run discounts once to 2030, and because the
stored "Total Cost ($M)" is undiscounted regardless, comparing runs on the raw
column would silently compare undiscounted totals rather than the "cost in a
common year" the workshop's gamma is supposed to represent (see
CDR_Flex_Audit_2026-07-01.md finding #2). This script re-discounts every row
from its own Year back to a single common BASE_YEAR (2030) at DISCOUNT_RATE
(5%, matching Run.py's discount_rate) before summing, so gamma always compares
runs in 2030 dollars.

Input: a folder of *_Costs_CDR.xlsx files (default Output/Results/), one of
which must be the perfect-foresight baseline produced by
`python Run.py ... --perfect-foresight -o pf_baseline` (Task 2). Each file has
columns Year, Technology, Demand, Storage Capacity, Limits,
Optimized Deployment (MtCO2), Total Cost ($M), Penalty Demand, Penalty
Storage, Source.

Subsidy handling (fixed 2026-07-09; formerly a documented gross-only gap):
Run.py now writes a "Subsidy ($M)" column into *_Costs_CDR.xlsx, recording
each row's EFFECTIVE subsidy min(params.subsidy, params.cost) * deployment,
mirroring the objective's max(cost - subsidy, 0) floor in
functions_params.total_cost. This script discounts that column identically
to costs and reports gross cost, subsidy outlay, and net cost per run;
gamma and cost uplift are computed from NET cost. Files that predate the
column get net = gross and a printed warning naming them: if such a file
came from a --subsidy run or a subsidy-populated input file, its gamma is
gross and overstated, and the run should be regenerated with the current
Run.py rather than trusted.

Output, written to Output/Analysis/:
- gamma_summary.csv and a printed table: one row per run, with gross
  discounted cost, subsidy outlay, and net discounted cost (all 2030
  dollars), total penalty cost, cumulative unmet demand (Mt),
  gamma = net run cost / net PF cost, and cost uplift in dollars and percent.
- cost_uplift_by_foresight.png: a bar chart of cost uplift (%) across runs
  that follow the main.py sweep naming convention.

Run with: python analyze.py [-f Output/Results] [--pf-name pf_baseline] [-o Output/Analysis]
"""

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

DISCOUNT_RATE = 0.05
BASE_YEAR = 2030

# main.py names sweep outputs "I{growth_rate_pct}F{foresight}D{decision_period}"
# (see main.py's output_name construction). test_run and pf_baseline don't match
# and are reported with parsed parameters left blank instead of raising.
FILENAME_RE = re.compile(r"^I(?P<rate>\d+)F(?P<foresight>\d+)D(?P<dp>\d+)$")


def discount_to_base(df):
    """Return a copy of df with a Discounted Cost ($M) column: each row's
    (undiscounted) Total Cost ($M) discounted from its own Year back to
    BASE_YEAR at DISCOUNT_RATE, so rows from any year are on the same
    2030-dollar basis before being summed. When the file carries the
    "Subsidy ($M)" column (written by Run.py since 2026-07-09), it is
    discounted identically into Discounted Subsidy ($M); older files get a
    zero column and are reported as un-nettable by summarize_run."""
    df = df.copy()
    factor = (1 + DISCOUNT_RATE) ** (df["Year"] - BASE_YEAR)
    df["Discounted Cost ($M)"] = df["Total Cost ($M)"] / factor
    if "Subsidy ($M)" in df.columns:
        df["Discounted Subsidy ($M)"] = df["Subsidy ($M)"] / factor
    else:
        df["Discounted Subsidy ($M)"] = 0.0
    return df


def parse_run_params(run_name):
    """Parse the I{rate}F{foresight}D{dp} convention out of a run name (the
    filename stem with _Costs_CDR removed), e.g. 'I10F20D10' -> rate=10,
    foresight=20, dp=10. Returns None for names that don't match (test_run,
    pf_baseline), which callers should handle by reporting the run without
    parsed parameters rather than skipping it."""
    m = FILENAME_RE.match(run_name)
    if not m:
        return None
    return {
        "growth_rate_pct": int(m.group("rate")),
        "foresight": int(m.group("foresight")),
        "decision_period": int(m.group("dp")),
    }


def summarize_run(path):
    """Read one *_Costs_CDR.xlsx file and compute its discounted total cost,
    total penalty cost, and cumulative unmet demand."""
    df = pd.read_excel(path)
    has_subsidy_col = "Subsidy ($M)" in df.columns
    df = discount_to_base(df)

    total_discounted_cost = df["Discounted Cost ($M)"].sum()
    total_subsidy_outlay = df["Discounted Subsidy ($M)"].sum()
    total_net_cost = total_discounted_cost - total_subsidy_outlay
    total_penalty_cost = (df["Penalty Demand"] + df["Penalty Storage"]).sum()

    # Demand is repeated once per technology row for a given year (it is not
    # technology-specific), so take "first" rather than summing it; deployment
    # is technology-specific and must be summed across technologies.
    year_stats = df.groupby("Year").agg(
        Demand=("Demand", "first"),
        Deployment=("Optimized Deployment (MtCO₂)", "sum"),
    )
    cumulative_unmet_demand = (year_stats["Demand"] - year_stats["Deployment"]).clip(lower=0).sum()

    run_name = path.stem.replace("_Costs_CDR", "")
    params = parse_run_params(run_name)

    return {
        "run": run_name,
        "growth_rate_pct": params["growth_rate_pct"] if params else None,
        "foresight": params["foresight"] if params else None,
        "decision_period": params["decision_period"] if params else None,
        "gross_discounted_cost_M": total_discounted_cost,
        "subsidy_outlay_M": total_subsidy_outlay,
        "net_discounted_cost_M": total_net_cost,
        "has_subsidy_column": has_subsidy_col,
        "total_penalty_cost_M": total_penalty_cost,
        "cumulative_unmet_demand_Mt": cumulative_unmet_demand,
    }


def main():
    parser = argparse.ArgumentParser(description="Compute gamma (cost of inflexibility) across CDR_Flex runs.")
    parser.add_argument("-f", "--folder", default="Output/Results",
                         help="Folder containing *_Costs_CDR.xlsx files")
    parser.add_argument("--pf-name", default="pf_baseline",
                         help="Run name (filename without _Costs_CDR.xlsx) to use as the perfect-foresight baseline")
    parser.add_argument("-o", "--output-folder", default="Output/Analysis",
                         help="Where to write the summary CSV and chart")
    args = parser.parse_args()

    files = sorted(Path(args.folder).glob("*_Costs_CDR.xlsx"))
    if not files:
        raise SystemExit(f"No *_Costs_CDR.xlsx files found in {args.folder}")

    summary = pd.DataFrame([summarize_run(f) for f in files])

    pf_rows = summary[summary["run"] == args.pf_name]
    if pf_rows.empty:
        raise SystemExit(
            f"No run named '{args.pf_name}' found among {sorted(summary['run'])}. "
            "Run `python Run.py ... --perfect-foresight -o pf_baseline` first (Task 2)."
        )
    pf_cost = pf_rows.iloc[0]["net_discounted_cost_M"]

    # gamma and uplift compare NET (after-subsidy) costs, so a subsidy that
    # lowers a run's effective cost shows up as a saving rather than being
    # misread as a cost increase (the pre-2026-07-09 gross-only behavior).
    summary["gamma"] = summary["net_discounted_cost_M"] / pf_cost
    summary["cost_uplift_M"] = summary["net_discounted_cost_M"] - pf_cost
    summary["cost_uplift_pct"] = 100 * summary["cost_uplift_M"] / pf_cost

    legacy = summary[~summary["has_subsidy_column"]]["run"].tolist()
    if legacy:
        print("\nWARNING: these files predate Run.py's 'Subsidy ($M)' column and are "
              f"treated as unsubsidized (net = gross): {legacy}. If any of them was a "
              "--subsidy run or used a subsidy-populated input file, its gamma is GROSS "
              "and overstated; re-run it with the current Run.py to get net figures.")
    summary = summary.sort_values(["foresight", "decision_period", "growth_rate_pct", "run"], na_position="last")

    out_dir = Path(args.output_folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "gamma_summary.csv"
    summary.to_csv(csv_path, index=False)

    print(f"\nDiscounting basis: 2030 dollars at {DISCOUNT_RATE:.0%} (base_year={BASE_YEAR})")
    print(f"Perfect-foresight baseline ('{args.pf_name}'): ${pf_cost:,.1f}M\n")
    with pd.option_context("display.float_format", "{:,.2f}".format, "display.max_columns", None, "display.width", 160):
        print(summary.to_string(index=False))
    print(f"\nSummary CSV saved to {csv_path}")

    # Bar chart: cost uplift vs. foresight, matching Run.py's stacked-area plot style
    plot_df = summary[summary["foresight"].notna()].copy()
    if plot_df.empty:
        print("\nNo runs matched the I{rate}F{sight}D{dp} sweep naming convention "
              "(only test_run/pf_baseline-style names found) - skipping the bar chart. "
              "Run main.py's sweep to populate it.")
        return

    plot_df = plot_df.sort_values("foresight")
    plt.figure(figsize=(12, 6))
    plt.bar(plot_df["run"], plot_df["cost_uplift_pct"], color="maroon")
    plt.xlabel("Run (sorted by foresight)")
    plt.ylabel("Cost Uplift vs. Perfect Foresight (%)")
    plt.title("Cost of Inflexibility by Run (gamma = run cost / PF cost)")
    plt.xticks(rotation=90)
    plt.grid(True, axis="y")
    plt.tight_layout()
    chart_path = out_dir / "cost_uplift_by_foresight.png"
    plt.savefig(chart_path)
    plt.close()
    print(f"Chart saved to {chart_path}")


if __name__ == "__main__":
    main()
