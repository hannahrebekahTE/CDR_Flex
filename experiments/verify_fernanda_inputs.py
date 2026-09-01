"""
experiments/verify_fernanda_inputs.py

Verifies the five new input workbooks Fernanda sent on 2026-08-21 (via email,
SharePoint link, unpacked from ~/Downloads/Input.zip into Fernanda Model/Input/,
copied into this repo's Input/ in Phase 0 of Workstream I) match the structure
the "Claude Code Prompt -- Fernanda Replication (Workstream I).md" execution
plan asserts they have, before anything downstream trusts them.

Read-only. Does not modify any workbook, does not touch Run.py,
functions_params.py, clean_data.py, or scenarios.json, and does not run the
model.

ASSUMPTIONS FLAGGED
1. "Counterpart" for each *_cow workbook. The execution plan says each _cow
   file "differs from its counterpart only in the 2030 row of Limit" without
   naming the counterpart explicitly. Inferred from the repo's own
   convention (README.md, Run.py's canonical command) that Input_final.xlsx
   *is* the Mod scenario baseline, no separate "Input_mod.xlsx" exists:
     Input_mod_cow.xlsx      counterpart: Input_final.xlsx
     Input_mod_high_cow.xlsx counterpart: Input_mod_high.xlsx
     Input_mod_low_cow.xlsx  counterpart: Input_mod_low.xlsx
   Confirmed correct empirically before writing this script: each pairing
   above differs in exactly one place (the 2030 Limit row) and nowhere else,
   across every sheet. A wrong pairing would show differences everywhere.
2. Tolerance. The execution plan specifies "float tolerance of 1e-9, not
   exact equality" without specifying relative vs. absolute. Used here as
   both rtol=1e-9 and atol=1e-9 in numpy.isclose (belt and suspenders: rtol
   handles large values like Limit/CDR_Demand in tCO2, atol handles values
   at or near zero, e.g. Subsidy). Correction to the plan's own claim: it
   states raw cell equality would report "spurious differences at roughly
   1e-13" from the Excel round-trip. Run against these five actual
   workbooks, every "identical" sheet reports max abs diff = 0.000e+00
   exactly, not 1e-13. The tolerance is kept anyway, both because the plan
   asks for it explicitly and because it costs nothing when the true
   difference is zero, but the round-trip-noise justification does not
   apply to these particular files as shipped.
3. "Differs only in CDR_Demand and Storage_Capacity" (mod_high) and "only in
   CDR_Demand, Storage_Capacity, and Cost" (mod_low) are read as: every
   OTHER sheet (Limit, Subsidy, Rates, Rates (2)) is fully identical to
   Input_final.xlsx, not just unmentioned. Checked explicitly, not assumed.

Run with: python experiments/verify_fernanda_inputs.py
"""

import logging as logger

import numpy as np
import pandas as pd

logger.basicConfig(level=logger.INFO, filename="verify_fernanda_inputs.log")

RTOL = 1e-9
ATOL = 1e-9

SHEETS = ["CDR_Demand", "Storage_Capacity", "Cost", "Limit", "Subsidy", "Rates", "Rates (2)"]

# tech-specific sheets carry {Tech}_{Level} columns; the two demand-side
# sheets carry "{Level} (tCO2)" columns instead (see clean_data.py's own
# substring-matching column convention, which this mirrors).
TECHNOLOGIES = ["DACCS", "AR", "BECCS", "EW", "BC", "OAE"]


def load_sheet(path, sheet):
    return pd.read_excel(path, sheet_name=sheet)


def sheet_max_abs_diff(df_a, df_b):
    """Row-align on Year, then return the largest absolute difference across
    every shared non-Year column. Raises if the column sets differ, since
    that is a structural problem no tolerance should paper over."""
    if list(df_a.columns) != list(df_b.columns):
        raise AssertionError(f"column mismatch: {list(df_a.columns)} vs {list(df_b.columns)}")
    merged = df_a.merge(df_b, on="Year", suffixes=("_a", "_b"))
    cols = [c for c in df_a.columns if c != "Year"]
    diffs = [np.abs(merged[f"{c}_a"] - merged[f"{c}_b"]).max() for c in cols]
    return max(diffs)


def sheets_close(df_a, df_b, rtol=RTOL, atol=ATOL):
    merged = df_a.merge(df_b, on="Year", suffixes=("_a", "_b"))
    cols = [c for c in df_a.columns if c != "Year"]
    return all(
        np.isclose(merged[f"{c}_a"], merged[f"{c}_b"], rtol=rtol, atol=atol, equal_nan=True).all()
        for c in cols
    )


def assert_sheets_identical(path_a, path_b, sheets, label):
    for sheet in sheets:
        df_a = load_sheet(path_a, sheet)
        df_b = load_sheet(path_b, sheet)
        close = sheets_close(df_a, df_b)
        max_diff = sheet_max_abs_diff(df_a, df_b)
        status = "PASS" if close else "FAIL"
        RESULTS.append((label, f"{sheet} identical", status, f"max abs diff = {max_diff:.3e}"))
        if not close:
            raise AssertionError(f"{label}: sheet {sheet} is not identical within tolerance "
                                  f"(max abs diff = {max_diff:.3e})")


def find_level_column(columns, level):
    """CDR_Demand / Storage_Capacity columns are named '{Level} (tCO2)', not
    a bare level name, mirroring clean_data.py's own substring-matching
    convention. Find the one column containing `level` as a whole word
    (so "Low" doesn't also match a hypothetical "Low (something)-High" typo)."""
    matches = [c for c in columns if level in c.split(" (")[0].split("_")]
    if len(matches) != 1:
        raise AssertionError(f"expected exactly one column matching level '{level}' in {columns}, "
                              f"found {matches}")
    return matches[0]


def assert_medium_takes_level_from_year(
    path_new, path_old, sheet, source_column_old, target_column="Medium", shock_year=2065, label=""
):
    """Assert that in path_new's `sheet`, the Medium column equals path_old's
    Medium column before shock_year, and equals path_old's source_column_old
    from shock_year on (e.g. Medium takes High from 2065)."""
    df_new = load_sheet(path_new, sheet)
    df_old = load_sheet(path_old, sheet)

    new_medium_actual = find_level_column(df_new.columns, target_column)
    old_medium_actual = find_level_column(df_old.columns, target_column)
    old_source_actual = find_level_column(df_old.columns, source_column_old)

    df_new = df_new.rename(columns={new_medium_actual: "Medium"})
    df_old = df_old.rename(columns={old_medium_actual: "Medium", old_source_actual: "Source"})

    merged = df_new[["Year", "Medium"]].merge(
        df_old[["Year", "Medium", "Source"]], on="Year", suffixes=("_new", "_old")
    )

    before = merged[merged["Year"] < shock_year]
    after = merged[merged["Year"] >= shock_year]

    new_col = "Medium_new"
    old_medium_col = "Medium_old"
    old_source_col = "Source"

    before_close = np.isclose(before[new_col], before[old_medium_col], rtol=RTOL, atol=ATOL).all()
    after_close = np.isclose(after[new_col], after[old_source_col], rtol=RTOL, atol=ATOL).all()

    before_diff = np.abs(before[new_col] - before[old_medium_col]).max() if len(before) else 0.0
    after_diff = np.abs(after[new_col] - after[old_source_col]).max() if len(after) else 0.0

    RESULTS.append((label, f"{sheet}.{target_column} unchanged before {shock_year}",
                     "PASS" if before_close else "FAIL", f"max abs diff = {before_diff:.3e}"))
    RESULTS.append((label, f"{sheet}.{target_column} == {source_column_old} from {shock_year}",
                     "PASS" if after_close else "FAIL", f"max abs diff = {after_diff:.3e}"))

    if not (before_close and after_close):
        raise AssertionError(f"{label}: {sheet}.{target_column} did not match the expected "
                              f"before/after-{shock_year} pattern")


def assert_medium_takes_level_from_year_tech(
    path_new, path_old, sheet, source_level_old, shock_year=2065, label=""
):
    """Same as assert_medium_takes_level_from_year, but for the tech-specific
    sheets (Cost, Limit), which carry one {Tech}_{Level} column per
    technology instead of a single Medium column."""
    df_new = load_sheet(path_new, sheet)
    df_old = load_sheet(path_old, sheet)
    merged = df_new.merge(df_old, on="Year", suffixes=("_new", "_old"))
    before = merged[merged["Year"] < shock_year]
    after = merged[merged["Year"] >= shock_year]

    all_before_close, all_after_close = True, True
    worst_before, worst_after = 0.0, 0.0
    for tech in TECHNOLOGIES:
        new_col = f"{tech}_Medium_new"
        old_medium_col = f"{tech}_Medium_old"
        old_source_col = f"{tech}_{source_level_old}_old"

        b_close = np.isclose(before[new_col], before[old_medium_col], rtol=RTOL, atol=ATOL).all()
        a_close = np.isclose(after[new_col], after[old_source_col], rtol=RTOL, atol=ATOL).all()
        all_before_close &= b_close
        all_after_close &= a_close
        worst_before = max(worst_before, np.abs(before[new_col] - before[old_medium_col]).max())
        worst_after = max(worst_after, np.abs(after[new_col] - after[old_source_col]).max())

    RESULTS.append((label, f"{sheet}.Medium unchanged before {shock_year} (all 6 techs)",
                     "PASS" if all_before_close else "FAIL", f"max abs diff = {worst_before:.3e}"))
    RESULTS.append((label, f"{sheet}.Medium == {source_level_old} from {shock_year} (all 6 techs)",
                     "PASS" if all_after_close else "FAIL", f"max abs diff = {worst_after:.3e}"))

    if not (all_before_close and all_after_close):
        raise AssertionError(f"{label}: {sheet}.Medium did not match the expected "
                              f"before/after-{shock_year} pattern across all technologies")


def assert_cow_differs_only_at_2030_limit(path_cow, path_counterpart, label):
    for sheet in SHEETS:
        df_cow = load_sheet(path_cow, sheet)
        df_counterpart = load_sheet(path_counterpart, sheet)
        if sheet == "Limit":
            merged = df_cow.merge(df_counterpart, on="Year", suffixes=("_cow", "_base"))
            cols = [c for c in df_cow.columns if c != "Year"]
            row_close = pd.Series(
                np.all(
                    [np.isclose(merged[f"{c}_cow"], merged[f"{c}_base"], rtol=RTOL, atol=ATOL) for c in cols],
                    axis=0,
                ),
                index=merged["Year"],
            )
            diverging_years = row_close[~row_close].index.tolist()
            ok = diverging_years == [2030]
            RESULTS.append((label, "Limit differs only at Year 2030", "PASS" if ok else "FAIL",
                             f"diverging years = {diverging_years}"))
            if not ok:
                raise AssertionError(f"{label}: Limit sheet diverges from its counterpart at "
                                      f"{diverging_years}, expected exactly [2030]")
        else:
            close = sheets_close(df_cow, df_counterpart)
            max_diff = sheet_max_abs_diff(df_cow, df_counterpart)
            RESULTS.append((label, f"{sheet} identical to counterpart", "PASS" if close else "FAIL",
                             f"max abs diff = {max_diff:.3e}"))
            if not close:
                raise AssertionError(f"{label}: sheet {sheet} differs from its counterpart "
                                      f"outside of Limit (max abs diff = {max_diff:.3e})")

    limit_cow = load_sheet(path_cow, "Limit")
    distinct_rows = limit_cow.drop(columns="Year").round(9).drop_duplicates().shape[0]
    ok = distinct_rows == 1
    RESULTS.append((label, "Limit sheet is flat across all 71 years", "PASS" if ok else "FAIL",
                     f"{distinct_rows} distinct row(s)"))
    if not ok:
        raise AssertionError(f"{label}: Limit sheet has {distinct_rows} distinct rows, expected 1 "
                              f"(perfect-conditions Limit should hold the plateau value for every year)")


RESULTS = []


def main():
    logger.info("Starting Fernanda input verification")

    # 1. Input_mod_high.xlsx: only CDR_Demand and Storage_Capacity differ
    #    from Input_final.xlsx, only from 2065, Medium taking High.
    label = "Input_mod_high vs Input_final"
    assert_sheets_identical(
        "Input/Input_final.xlsx", "Input/Input_mod_high.xlsx",
        ["Cost", "Limit", "Subsidy", "Rates", "Rates (2)"], label,
    )
    assert_medium_takes_level_from_year(
        "Input/Input_mod_high.xlsx", "Input/Input_final.xlsx", "CDR_Demand",
        source_column_old="High", target_column="Medium", label=label,
    )
    assert_medium_takes_level_from_year(
        "Input/Input_mod_high.xlsx", "Input/Input_final.xlsx", "Storage_Capacity",
        source_column_old="High", target_column="Medium", label=label,
    )
    logger.info(f"{label}: all assertions passed")

    # 2. Input_mod_low.xlsx: CDR_Demand and Storage_Capacity differ (Medium
    #    takes Low from 2065), Cost differs too (Medium takes HIGH from
    #    2065 -- the asymmetric case named explicitly in the execution
    #    plan). Limit, Subsidy, Rates, Rates (2) unchanged.
    label = "Input_mod_low vs Input_final"
    assert_sheets_identical(
        "Input/Input_final.xlsx", "Input/Input_mod_low.xlsx",
        ["Limit", "Subsidy", "Rates", "Rates (2)"], label,
    )
    assert_medium_takes_level_from_year(
        "Input/Input_mod_low.xlsx", "Input/Input_final.xlsx", "CDR_Demand",
        source_column_old="Low", target_column="Medium", label=label,
    )
    assert_medium_takes_level_from_year(
        "Input/Input_mod_low.xlsx", "Input/Input_final.xlsx", "Storage_Capacity",
        source_column_old="Low", target_column="Medium", label=label,
    )
    assert_medium_takes_level_from_year_tech(
        "Input/Input_mod_low.xlsx", "Input/Input_final.xlsx", "Cost",
        source_level_old="High", label=label,
    )
    logger.info(f"{label}: all assertions passed")

    # 3. Each *_cow workbook differs from its counterpart only at the 2030
    #    row of Limit, and its own Limit sheet is flat across all 71 years.
    cow_pairs = [
        ("Input/Input_mod_cow.xlsx", "Input/Input_final.xlsx", "Input_mod_cow vs Input_final"),
        ("Input/Input_mod_high_cow.xlsx", "Input/Input_mod_high.xlsx", "Input_mod_high_cow vs Input_mod_high"),
        ("Input/Input_mod_low_cow.xlsx", "Input/Input_mod_low.xlsx", "Input_mod_low_cow vs Input_mod_low"),
    ]
    for path_cow, path_counterpart, label in cow_pairs:
        assert_cow_differs_only_at_2030_limit(path_cow, path_counterpart, label)
        logger.info(f"{label}: all assertions passed")

    print(f"\n{'Group':<38} {'Assertion':<52} {'Status':<6} Detail")
    print("-" * 130)
    for group, assertion, status, detail in RESULTS:
        print(f"{group:<38} {assertion:<52} {status:<6} {detail}")

    n_pass = sum(1 for r in RESULTS if r[2] == "PASS")
    print(f"\n{n_pass}/{len(RESULTS)} assertions passed.")
    logger.info(f"{n_pass}/{len(RESULTS)} assertions passed")
    print("\nAll five shipped workbooks verified against the execution plan's stated structure.")


if __name__ == "__main__":
    main()
