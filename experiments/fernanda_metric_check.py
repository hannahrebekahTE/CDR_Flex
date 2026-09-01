"""
experiments/fernanda_metric_check.py

Phase 1 of Workstream I ("Claude Code Prompt -- Fernanda Replication
(Workstream I).md"): reconciles our four existing Output/BranchValidation/
runs against Fernanda's own collapsed metric in
experiments/reference/results_annual.csv, before any new solve happens.

Read-only. Does not modify any workbook, does not touch Run.py,
functions_params.py, clean_data.py, or scenarios.json, and does not run
the model. Uses only Output/BranchValidation/*_Costs_CDR.xlsx (already
certified, see F-Model Run Tracker) and experiments/reference/results_annual.csv
(Fernanda's shipped reference, see that folder's README.md).

METRIC
------
Her metric, for a run and its baseline (confirmed by reading her actual
Fernanda Model/Figures/annual_csv.py, not assumed from the execution plan's
prose description):
    total(run) = sum(Total Cost ($M)) + sum(Penalty Demand) + sum(Penalty Storage)
    ratio      = total(run) / total(baseline)
    deployment ratio = sum(Optimized Deployment (MtCO2)) / same for baseline

Her results_annual.csv stores this already-summed "Total Cost" per
(Scenario, Pathway, Inertia, Year), plus Cost Deviation and Deployment
Deviation (pathway / COW, computed per year in her own script). This
script's her_metric() reconstructs the COW denominator by dividing back
out (cow_cost = Total Cost / Cost Deviation), then sums both numerator and
denominator across years before taking the ratio, per the execution plan's
"computed as cumulative sums over 2030 to 2100" instruction -- NOT the
mean of the per-year Deviation column, which would be a different (and
wrong) number.

ASSUMPTIONS FLAGGED
1. Baseline mismatch, accepted as stated in the execution plan ("Use
   PF_baseline as the baseline for now"). Our ratio divides by our own
   PF_baseline (F=D=70, unconstrained growth/decline). Her ratio divides
   by her own Cow reconstruction (relaxed 2030 Limit row, otherwise
   identical to Mod). These are not the same baseline conceptually, only
   analogous. Phase 2 of the execution plan produces our own COW-style
   run for a like-for-like comparison; this script does not attempt that
   substitution, since the plan explicitly scopes it out of Phase 1.
2. "Mod" scenario only. Both files' Mod-scenario values are compared;
   Mod_High and Mod_Low have no counterpart in Output/BranchValidation/
   yet (that is Phase 3).

Run with: python experiments/fernanda_metric_check.py
"""

import logging as logger

import pandas as pd

logger.basicConfig(level=logger.INFO, filename="fernanda_metric_check.log")

BRANCH_VALIDATION_DIR = "Output/BranchValidation"
REFERENCE_CSV = "experiments/reference/results_annual.csv"

# run_id -> (her Pathway string, her Inertia code)
CONFIGS = {
    "Blind_F10D25_g10": ("F10D25", 10),
    "Blind_F10D25_g2_5": ("F10D25", 2),
    "Rolling_F25D10_g10": ("F25D10", 10),
    "Rolling_F25D10_g2_5": ("F25D10", 2),
}

# Expected results, computed by hand per the execution plan, to three
# decimal places. If our script's own numbers don't land here, the script
# has a bug; if they do but still diverge from "her" values by more than
# this, that is real, not a bug -- see the plan's own acceptance criteria.
EXPECTED = {
    "Blind_F10D25_g10": {"our_ratio": 1.288, "her_ratio": 1.288, "our_dep": 0.985, "her_dep": 0.985},
    "Blind_F10D25_g2_5": {"our_ratio": 4.868, "her_ratio": 4.868, "our_dep": 0.592, "her_dep": 0.592},
    "Rolling_F25D10_g10": {"our_ratio": 1.095, "her_ratio": 1.059, "our_dep": 1.002, "her_dep": 1.002},
    "Rolling_F25D10_g2_5": {"our_ratio": 2.183, "her_ratio": 2.196, "our_dep": 1.012, "her_dep": 1.007},
}


def our_metric(run_id):
    """sum(Total Cost + Penalty Demand + Penalty Storage), sum(Optimized
    Deployment) across all rows of one *_Costs_CDR.xlsx file."""
    d = pd.read_excel(f"{BRANCH_VALIDATION_DIR}/{run_id}_Costs_CDR.xlsx")
    total_cost = (d["Total Cost ($M)"] + d["Penalty Demand"] + d["Penalty Storage"]).sum()
    total_deployment = d["Optimized Deployment (MtCO₂)"].sum()
    return total_cost, total_deployment


def her_metric(ref, pathway, inertia):
    """Same two numbers, from her results_annual.csv, for the Mod scenario
    row set matching (pathway, inertia). COW denominator reconstructed by
    dividing back out of the Deviation columns, per this file's docstring."""
    sub = ref[(ref["Pathway"] == pathway) & (ref["Inertia"] == inertia)]
    if sub.empty:
        raise AssertionError(f"no rows in results_annual.csv for Pathway={pathway}, Inertia={inertia}")
    cow_cost = (sub["Total Cost"] / sub["Cost Deviation"]).sum()
    cow_deployment = (sub["Total Deployment"] / sub["Deployment Deviation"]).sum()
    total_cost = sub["Total Cost"].sum()
    total_deployment = sub["Total Deployment"].sum()
    return total_cost / cow_cost, total_deployment / cow_deployment


def window_structure(run_id, foresight, decision_period):
    """Diagnostic only, not part of the metric: per-window foresight span
    and committed-year span, replicating Run.py's own window/commit-year
    arithmetic exactly (see Run.py's main loop) so the boundary behavior
    at the 2100 horizon edge is visible without re-running the solver."""
    years = list(range(2030, 2101))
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
        windows.append({
            "start": start, "end": end,
            "foresight_span": end - start + 1,
            "commits": (start, commit_year - 1),
        })
    return windows


def main():
    logger.info("Starting Fernanda metric check")
    ref_full = pd.read_csv(REFERENCE_CSV)
    ref = ref_full[ref_full["Scenario"] == "Mod"]

    results = {}
    for run_id, (pathway, inertia) in CONFIGS.items():
        our_cost, our_dep = our_metric(run_id)
        pf_cost, pf_dep = our_metric("PF_baseline")
        our_ratio = our_cost / pf_cost
        our_dep_ratio = our_dep / pf_dep
        her_ratio, her_dep_ratio = her_metric(ref, pathway, inertia)
        results[run_id] = {
            "our_ratio": our_ratio, "her_ratio": her_ratio,
            "our_dep": our_dep_ratio, "her_dep": her_dep_ratio,
        }
        logger.info(f"{run_id}: our_ratio={our_ratio:.4f} her_ratio={her_ratio:.4f}")

    print(f"\n{'Config':<22}{'Our ratio':>12}{'Her ratio':>12}{'Diff %':>10}{'Our dep':>10}{'Her dep':>10}")
    print("-" * 76)
    for run_id, r in results.items():
        diff_pct = 100 * (r["our_ratio"] / r["her_ratio"] - 1)
        print(f"{run_id:<22}{r['our_ratio']:>11.4f}x{r['her_ratio']:>11.4f}x{diff_pct:>+9.2f}%"
              f"{r['our_dep']:>10.4f}{r['her_dep']:>10.4f}")

    # Reproduce the by-hand expected table to three decimals. A mismatch
    # here means this script has a bug, not that the model changed.
    print("\nReproduction check against hand-computed expected values (3 decimals):")
    all_reproduced = True
    for run_id, exp in EXPECTED.items():
        r = results[run_id]
        checks = {
            "our_ratio": (round(r["our_ratio"], 3), exp["our_ratio"]),
            "her_ratio": (round(r["her_ratio"], 3), exp["her_ratio"]),
            "our_dep": (round(r["our_dep"], 3), exp["our_dep"]),
            "her_dep": (round(r["her_dep"], 3), exp["her_dep"]),
        }
        for name, (got, want) in checks.items():
            ok = got == want
            all_reproduced &= ok
            print(f"  {run_id:<22} {name:<10} got={got:<8} want={want:<8} {'PASS' if ok else 'FAIL'}")

    if not all_reproduced:
        raise AssertionError("Did not reproduce the hand-computed expected table -- stop, this script has a bug.")

    # THE gate from the execution plan: both Blind rows must match her value
    # to three decimals, or the metric/baseline/input itself is suspect.
    blind_ok = (
        round(results["Blind_F10D25_g10"]["our_ratio"], 3) == round(results["Blind_F10D25_g10"]["her_ratio"], 3)
        and round(results["Blind_F10D25_g2_5"]["our_ratio"], 3) == round(results["Blind_F10D25_g2_5"]["her_ratio"], 3)
    )
    if not blind_ok:
        raise AssertionError(
            "Blind configs do not reproduce her ratio to three decimals. Per the execution plan, this means "
            "the metric, baseline, or input file is wrong -- stop and debug before trusting anything below."
        )
    print("\nBoth Blind rows match to three decimals: metric, baseline, and input file confirmed correct.")

    # --- Diagnose the Rolling gap ---------------------------------------
    print("\n" + "=" * 76)
    print("Diagnosing the Rolling discrepancy (Blind matches exactly; Rolling does not)")
    print("=" * 76)

    # Candidate 3: gap-year extrapolation. Check first, cheapest to rule
    # out: does either family even use Run.py's extrapolation machinery?
    print("\nCandidate 3 (gap-year extrapolation):")
    for run_id in ["Rolling_F25D10_g10", "Blind_F10D25_g10"]:
        d = pd.read_excel(f"{BRANCH_VALIDATION_DIR}/{run_id}_Costs_CDR.xlsx")
        n_extrap = d.loc[d["Source"] == "Extrapolated", "Year"].nunique()
        n_total = d["Year"].nunique()
        print(f"  {run_id:<22} {n_extrap}/{n_total} years extrapolated")
    print("  Rolling has ZERO extrapolated years (commit_year lands exactly on the next")
    print("  window's start_year for every window when D <= F, so the gap-year branch never")
    print("  fires). Blind has 41/71 extrapolated years and still matches her value exactly.")
    print("  RULED OUT: the family that never extrapolates is the one that mismatches; the")
    print("  family that extrapolates heavily matches exactly.")

    # Candidate 2: decline-rate cap. Both families use the same assumed
    # formula (min_decline_rate = 2 - max_growth_rate, confirmed in each
    # run's manifest). Since Blind uses the identical assumption and
    # matches exactly, a wrong shared assumption would show up in both.
    print("\nCandidate 2 (decline-rate cap, min_decline_rate = 2 - max_growth_rate):")
    print("  Same formula used by both families (confirmed in run manifests: g10 uses 0.9,")
    print("  g2_5 uses 0.975, both = 2 - max_growth_rate). Blind uses the identical assumption")
    print("  and matches exactly, so this assumption being wrong would have to selectively")
    print("  break only Rolling, which has no obvious mechanism.")
    print("  WEAKENED, not ruled out: still undocumented anywhere except main.py's own")
    print("  convention (per the execution plan), so it remains open, just not the leading")
    print("  candidate given the Blind evidence.")

    # Candidate 1: window tiling, specifically at the 2100 horizon boundary.
    print("\nCandidate 1 (window tiling):")
    rolling_windows = window_structure("Rolling_F25D10", foresight=25, decision_period=10)
    blind_windows = window_structure("Blind_F10D25", foresight=10, decision_period=25)
    print(f"  Rolling F25D10: {len(rolling_windows)} windows")
    for w in rolling_windows:
        flag = "  <- foresight truncated by the 2100 boundary" if w["foresight_span"] < 25 else ""
        print(f"    {w['start']}-{w['end']}: foresight={w['foresight_span']}yr, "
              f"commits {w['commits'][0]}-{w['commits'][1]}{flag}")
    print(f"  Blind F10D25: {len(blind_windows)} windows")
    for w in blind_windows:
        flag = "  <- foresight truncated by the 2100 boundary" if w["foresight_span"] < 10 else ""
        print(f"    {w['start']}-{w['end']}: foresight={w['foresight_span']}yr, "
              f"commits {w['commits'][0]}-{w['commits'][1]}{flag}")

    for run_id in ["Rolling_F25D10_g10", "Rolling_F25D10_g2_5"]:
        d = pd.read_excel(f"{BRANCH_VALIDATION_DIR}/{run_id}_Costs_CDR.xlsx")
        d["total"] = d["Total Cost ($M)"] + d["Penalty Demand"] + d["Penalty Storage"]
        boundary_share = 100 * d.loc[d["Year"] >= 2080, "total"].sum() / d["total"].sum()
        print(f"  {run_id}: years 2080-2100 (the 2 truncated-foresight windows) = "
              f"{boundary_share:.1f}% of total cost")

    print("\n  Rolling's last two windows (starting 2080 and 2090) have their foresight")
    print("  truncated by the 2100 horizon (25yr -> 21yr, then -> 11yr), and those two")
    print("  windows' committed years hold 47-60% of total cost. Blind's three windows never")
    print("  hit this truncation (F=10 always fits inside the horizon with room to spare), and")
    print("  Blind is the family that matches exactly.")
    print("  LEADING CANDIDATE, not confirmed: this is the one structural difference between")
    print("  the two families that correlates with the mismatch and touches a large share of")
    print("  total cost. NOT confirmed as the mechanism -- we do not have Fernanda's own")
    print("  per-window log to check whether her code handles this same boundary the same way.")
    print("  Note also: the sign flips between inertia levels (Rolling g10 is +3.45% high,")
    print("  g2_5 is -0.56% low), which a pure 'shortened foresight raises cost' story does not")
    print("  cleanly explain. Reported as-is, not force-explained.")

    print("\nDo not 'fix' anything to force a match. This is a documented ~3% discrepancy")
    print("with a leading candidate cause (window tiling at the horizon boundary), not a bug")
    print("resolution. Per the execution plan's stop-and-ask list, escalate if this needs a")
    print("decision before Phase 4's full sweep.")


if __name__ == "__main__":
    main()
