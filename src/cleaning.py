"""
Stateless, row-preserving cleaning rules. The same code runs on train, test and client input;
anything that learns from data belongs in the Pipeline instead.
"""
import numpy as np
import pandas as pd


def clean(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Applies every cleaning rule from the EDA, in order. Same rows, same order; columns missing from
    `df` (e.g. in client input) are skipped.
    """
    rules = cfg["cleaning"]
    out = fix_types(df, cfg)
    out = blank_placeholders(out, rules["placeholder_values"])
    flag_invalid_values(out, rules["validity_rules"], rules["validity_tolerance"])
    if rules["recover_gap_identity"]:
        out = recover_gap_identity(out)       # after blanking, so the -4 codes are recovered too
    return fill_structural_zeros(out, rules["structural_zeros"])


def fix_types(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    The purchase date becomes a datetime, and count columns become float so train (which has
    NaNs) and test get the same dtypes.
    """
    out = df.copy()
    date_column = cfg["data"]["date_column"]
    if date_column in out.columns:
        out[date_column] = pd.to_datetime(out[date_column], errors="coerce")
    for col in cfg["cleaning"]["float_columns"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    return out


def blank_placeholders(df: pd.DataFrame, placeholder_values: list) -> pd.DataFrame:
    """Impossible values used as codes (1e9) become NaN in every numeric column (EDA 3.3)."""
    out = df.copy()
    numeric = out.select_dtypes("number").columns
    out[numeric] = out[numeric].mask(out[numeric].isin(placeholder_values))
    return out


def flag_invalid_values(df: pd.DataFrame, rules: dict, tol: float = 0.0) -> pd.DataFrame:
    """
    Applies {column: {"min": ..., "max": ...}} domain rules (either bound optional) and sets
    violations to NaN, in place (EDA 4.1-4.2). A bound is a number or the name of another column,
    e.g. a 365-day spend can't exceed all-time spend. `tol` allows for rounding in money values.
    A NaN on either side is never a violation.
    Returns the number of violations per column.
    """
    report_rows = []
    for column, bounds in rules.items():
        if column not in df.columns:
            continue
        values = df[column]
        lower = df[bounds["min"]] if isinstance(bounds.get("min"), str) else bounds.get("min")
        upper = df[bounds["max"]] if isinstance(bounds.get("max"), str) else bounds.get("max")
        violations = pd.Series(False, index=df.index)
        if lower is not None:
            violations |= values < lower - tol
        if upper is not None:
            violations |= values > upper + tol
        report_rows.append({"column": column, "rule": bounds, "violations": int(violations.sum())})
        df.loc[violations, column] = np.nan
    return pd.DataFrame(report_rows)


def recover_gap_identity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fills gaps in `days_since_previous_purchase` and `prior_mean_gap_days` with their exact value where the
    row allows it (EDA 9.1). Both follow from tenure and the prior purchase count, in every row where all
    are present:
      - one prior purchase: it is also the first one, so days since the previous purchase = tenure;
      - n >= 2 prior purchases: mean gap = (tenure - days since previous purchase) / (n - 1).
    Only NaN values are touched. A row missing a value the formula needs keeps its NaN, for the imputer.
    """
    needed = ["days_since_previous_purchase", "prior_mean_gap_days", "customer_tenure_days", "prior_purchase_count"]
    if not all(col in df.columns for col in needed):
        return df
    out = df.copy()
    days, gap = out["days_since_previous_purchase"], out["prior_mean_gap_days"]
    tenure, count = out["customer_tenure_days"], out["prior_purchase_count"]
    # Masks from the original values: each fill uses only values that were already there.
    days_from_tenure = days.isna() & (count == 1) & tenure.notna()
    days_from_gap = days.isna() & (count >= 2) & tenure.notna() & gap.notna()
    gap_from_days = gap.isna() & (count >= 2) & tenure.notna() & days.notna()
    out.loc[days_from_tenure, "days_since_previous_purchase"] = tenure[days_from_tenure]
    out.loc[days_from_gap, "days_since_previous_purchase"] = (
        tenure - gap * (count - 1))[days_from_gap].round()          # whole days, as in the raw data
    out.loc[gap_from_days, "prior_mean_gap_days"] = ((tenure - days) / (count - 1))[gap_from_days]
    return out


def fill_structural_zeros(df: pd.DataFrame, structural_zeros: dict) -> pd.DataFrame:
    """
    History values that don't exist yet, where 0 is their true meaning (EDA 6.1): with no earlier
    purchase there is no spend, and one value has no spread. `structural_zeros` maps a column to the
    [lowest, highest] prior purchase count where it is filled. Only NaN values are touched.
    """
    out = df.copy()
    if "prior_purchase_count" not in out.columns:
        return out
    count = out["prior_purchase_count"]
    for col, (lowest, highest) in structural_zeros.items():
        if col in out.columns:
            out.loc[out[col].isna() & count.between(lowest, highest), col] = 0.0
    return out


def drop_empty_rows(df: pd.DataFrame, feature_columns: list) -> pd.DataFrame:
    """
    Training data only: drops rows where every feature is empty (65 in train). They have a label
    but nothing to learn from. Never call it on data to predict: every row needs a prediction.
    """
    columns = [c for c in feature_columns if c in df.columns]
    return df[df[columns].notna().any(axis=1)]


def drop_duplicate_rows(df: pd.DataFrame, id_column: str = None) -> pd.DataFrame:
    """
    Training data only: drops exact duplicate rows and repeated ids (keeping the first).
    Never call it on data to predict: every row needs a prediction.
    """
    out = df.drop_duplicates()
    if id_column and id_column in out.columns:
        out = out.drop_duplicates(subset=id_column, keep="first")
    return out
