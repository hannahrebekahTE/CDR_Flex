"""
clean_data.py — Input preprocessing pipeline.

Pipeline position: runs before Run.py builds the optimization model.
Input:  Input_final.xlsx — a workbook with one sheet per parameter type
        (Costs, Limits, CDR_Demand, Storage_Capacity, Subsidy, etc.).
        A `scenario` dict (loaded from scenarios.json in Run.py) specifies
        which level (Low / Medium / High) to extract from each sheet.
Output: a single wide DataFrame, one row per year (2030–2100), with one
        column per parameter, scaled to the units the Pyomo model expects.

This file is not run directly. process_scenario_data() is called by Run.py.
"""

import pandas as pd
import re

# === Step 1: Load Excel File ===
def load_excel(file_path):
    """Load every sheet from the Excel workbook into a dict of DataFrames keyed by sheet name."""
    xls = pd.ExcelFile(file_path)
    return {sheet: pd.read_excel(xls, sheet_name=sheet) for sheet in xls.sheet_names}

# === Step 2: Define Scenario Selection (General & Technology-Specific Variables) ===
def select_scenario(sheets_data, scenario):
    """
    Extract the columns that correspond to the chosen scenario from each sheet.

    The `scenario` argument is a dict from scenarios.json. Each entry maps a
    sheet name to either:
      - a string (e.g. "Medium") for sheets with a single scenario column
        (CDR_Demand, Storage_Capacity), or
      - a nested dict {technology: level} for sheets with one column per
        technology (Cost, Limit, Subsidy).

    Column matching is substring-based: a column is kept if the scenario
    string appears anywhere in the column name. This is fragile if column
    names are inconsistent across Excel versions. (Known fragility — CLAUDE.md #7.)

    Note on cost levels: all scenarios currently use "Medium" cost values.
    Low-cost runs produced non-converging results, so Fernanda fixed costs at
    moderate across all scenarios. This is intentional.

    Note on subsidies: the Subsidy sheet is included but all values are zero.
    This is a deliberate placeholder — no Canadian subsidy data has been
    incorporated yet.
    """
    scenario_data = {}

    for sheet, selection in scenario.items():
        if sheet in sheets_data:
            df = sheets_data[sheet]
            selected_columns = ["Year"]

            # If the selection is a single string (not a dictionary), it's a general variable
            if isinstance(selection, str):
                selected_columns += [col for col in df.columns if selection in col]
            else:  # Otherwise, it's technology-specific
                for tech, level in selection.items():
                    selected_columns += [col for col in df.columns if tech in col and level in col]

            scenario_data[sheet] = df[selected_columns]

    return scenario_data

# === Step 3: Clean, Convert, and Interpolate Data ===

def clean_convert_interpolate(df):
    """
    Standardize a single sheet's DataFrame and fill in every year from 2030 to 2100.

    The Excel input only has values at benchmark years (e.g. 2030, 2050, 2100).
    The model needs a value for every single year in that range, so this function
    fills the gaps by linear interpolation — straight-line estimates between
    known data points. Years before 2030 or after 2100 are not extrapolated.
    """

    df = df.loc[:, ~df.columns.duplicated()].copy()
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df = df.dropna(subset=["Year"])

    def clean_numeric(value):
        if isinstance(value, str):
            return float(re.sub(r"[^\d.]", "", value)) if re.search(r"\d", value) else None
        return value

    for col in df.columns[1:]:
        df[col] = df[col].astype(str).map(clean_numeric)

    # Set Year as index for easier manipulation
    df = df.set_index("Year")

    # Reindex for interpolation and sort
    df_interpolated = df.reindex(range(2030, 2101)).sort_index().interpolate(method="linear").reset_index()

    return df_interpolated


def clean_column_name(col):
    """
    Strip scenario-level suffixes and unit strings from a column name.

    After scenario selection, column names still carry remnants like "Medium"
    or "(tCO₂)". Stripping them produces clean keys (e.g. "Cost_DACCS") that
    downstream code in Run.py can match predictably without knowing which
    scenario level was selected.
    """
    col = re.sub(r"\s*(Low|Medium|High)$", "", col)  # Remove scenario suffixes
    col = re.sub(r"\s*\(.*?\)", "", col)  # Remove units in parentheses
    col = re.sub(r"_+$", "", col)  # Remove trailing underscores
    return col

def rename_columns_with_sheet(sheet_name, df):
    """
    Prefix every non-Year column with its sheet name (e.g. "DACCS" from sheet
    "Cost" becomes "Cost_DACCS").

    When all sheets are concatenated into one wide DataFrame, columns from
    different sheets could collide on the same base name. Prefixing avoids that.
    """

    return df.rename(columns={col: f"{sheet_name}_{clean_column_name(col)}" for col in df.columns if col != "Year"})

def scale_selected_columns(df, scale_mapping):
    """Apply the unit-conversion multipliers in scale_mapping to matching columns."""
    scaled_df = df.copy()
    for pattern, scale in scale_mapping.items():
        matching_cols = [col for col in df.columns if re.search(pattern, col)]
        for col in matching_cols:
            scaled_df[col] = scaled_df[col] * scale  # ✅ Use multiplication
    return scaled_df


# Unit conversions applied to the final merged DataFrame before it is passed to Run.py.
# The Excel input uses tCO₂ for quantities and $/tCO₂ for costs; the model works
# internally in MtCO₂ and $/MtCO₂ to keep numbers a manageable size.
#   Quantities (demand, limits, storage): tCO₂ → MtCO₂   (× 1e-6)
#   Costs and subsidies:                  $/tCO₂ → $/MtCO₂ (× 1e6)
#
# Note: electricity and storage costs are already bundled into each technology's
# per-tonne cost in the Excel file — they are not broken out as separate columns.
# Kasra's original model separated electricity costs; disaggregating is possible
# later, but is not how this version works.
scale_mapping = {
    r"^CDR_Demand": 1e-6,
    r"^Limit": 1e-6,
    r"^Storage_Capacity": 1e-6,
    r"^Cost_": 1e6,              # ✅ Only match columns that *start with* "Cost_"
    r"^Subsidy_": 1e6,
}


def process_scenario_data(file_path, scenario):
    """
    Full preprocessing pipeline: load → select scenario → clean → interpolate → scale.

    This is the only function called externally (from Run.py). Everything above
    is a helper for this pipeline. Returns a single DataFrame with one row per
    year (2030–2100), ready for the Pyomo model to consume.

    Args:
        file_path: path to Input_final.xlsx
        scenario:  dict from scenarios.json specifying which level to extract
                   per sheet (e.g. {"Cost": {"DACCS": "Medium", ...}, ...})
    Returns:
        DataFrame with columns like CDR_Demand, Cost_DACCS, Limit_BECCS, etc.,
        scaled to MtCO₂ and $/MtCO₂.
    """

    # Load all sheets from the Excel file
    sheets_data = load_excel(file_path)

    # Extract relevant scenario-specific data
    scenario_data = select_scenario(sheets_data, scenario)

    # Process each selected sheet: clean, interpolate, and rename columns
    processed_data = {
        sheet: rename_columns_with_sheet(sheet, clean_convert_interpolate(df))
        for sheet, df in scenario_data.items()
    }

    # Concatenate all processed dataframes along columns
    final_df = pd.concat(processed_data.values(), axis=1)

    # Remove duplicate columns if any
    final_df = final_df.loc[:, ~final_df.columns.duplicated()]

    # Apply final column name cleaning to ensure consistency
    final_df.columns = [clean_column_name(col) for col in final_df.columns]
    final_df = scale_selected_columns(final_df, scale_mapping)

    return final_df
