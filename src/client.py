"""
Client interface: one purchase in; the chance of buying again within 90 days, the decision, the expected spend
with a range, the reasons behind both predictions (SHAP) and a suggested action out. The terminal command and
the local interface both call `predict_purchases`; the two models are combined only in `predict_both`.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.cleaning import clean, drop_duplicate_rows, drop_empty_rows
from src.data import feature_columns, join_clientes, load_raw, split_xyg
from src.explain import (high_spend_cut, load_task, shap_values, size_coverage, spend_interval, spend_range,
                         top_factors)
from src.predict import predict_both


# Segment: what the commercial team should do. Chosen by `segment`; the cuts are in config.yaml (client).
_SEGMENTS = {
    "welcome": "First purchase: follow up on the order and introduce their salesperson.",
    "retain": "Expected back among the top spenders: keep them close with dedicated account management.",
    "grow": "Expected back, below the top spenders: suggest related product lines to grow their basket.",
    "win_back": "A regular customer who may not return: call them with a win-back offer.",
    "nudge": "Unlikely to return soon: include them in a low-cost reminder or incentive campaign.",
}

# One extra line when this column lowers the chance most. Associations the model learned, not causes.
# No line for recency_ratio, gap_regularity or order_vs_usual: when they lower the chance, the row's value is
# usually the opposite of what a line would say (e.g. an order smaller than usual).
_DRIVER_ADVICE = {
    "days_since_previous_purchase": "It has been a while since their previous purchase: a reminder may help.",
    "prior_mean_gap_days": "They usually wait long between purchases: plan the next contact before their usual gap.",
    "purchase_count_30d": "They bought little in the last month: check in through their salesperson.",
    "purchase_count_90d": "They bought less often in the last 3 months: check in through their salesperson.",
    "purchase_count_180d": "They bought less often in the last 6 months: check in through their salesperson.",
    "purchase_count_365d": "They bought only a few times in the last year: a loyalty offer may raise their frequency.",
    "count_trend_90d": "Their purchases are slowing down compared with the 3 months before: ask why.",
    "prior_purchase_count": "They have little buying history: build the relationship.",
    "spend_30d": "They spent a lot in the last 30 days and may be stocked up: follow up later rather than now.",
    "spend_90d": "They spent little in the last 3 months: remind them of the product lines they used to buy.",
    "spend_180d": "They spent little in the last 6 months: remind them of the product lines they used to buy.",
    "spend_365d": "They spent little in the last year: a volume or loyalty offer may raise their spend.",
    "prior_total_spend": "A small customer so far: low-cost contact, such as a reminder campaign, fits best.",
    "spend_per_tenure_day": "They spend little for how long they have been a customer: a loyalty offer may help.",
}


def segment(prior_purchases: float, decision: int, spend: float, ctx: dict) -> str:
    """New customers first; then expected returners by predicted spend, and the others by how regular they were."""
    if not prior_purchases > 0:
        return "welcome"
    if decision == 1:
        return "retain" if spend >= ctx["high_spend_cut"] else "grow"
    return "win_back" if prior_purchases >= ctx["cfg"]["client"]["winback_min_purchases"] else "nudge"


def load_context(cfg: dict) -> dict:
    """
    Everything a prediction needs, loaded once: both saved models with their SHAP explainers, the latest
    training purchase of every customer (for returning customers), the spend range's margin and the
    high-spend cut. Loads only; never refits.
    """
    classification, regression = load_task(cfg, "classification"), load_task(cfg, "regression")
    train = drop_duplicate_rows(clean(load_raw(cfg, "train_file"), cfg), cfg["data"]["id_column"])
    train = drop_empty_rows(train.dropna(subset=[cfg["data"]["date_column"]]),
                            cfg["features"]["numeric"] + cfg["features"]["categorical"])
    latest = train.sort_values(cfg["data"]["date_column"]).groupby(cfg["data"]["group_column"]).tail(1)
    return {"cfg": cfg, "classification": classification, "regression": regression,
            "train": train, "latest": latest.set_index(cfg["data"]["group_column"]),
            "interval": spend_interval(cfg, regression["meta"]),
            "high_spend_cut": high_spend_cut(regression, cfg["client"]["high_spend_quantile"])}


def read_purchase(source, name: str = "The file") -> pd.DataFrame:
    """
    One purchase as a one-row DataFrame, from a CSV (the columns of test.csv) or a JSON object. `source` is a file
    path, or for the interface a file-like object; JSON is recognised by a path ending in .json.
    """
    if str(source).lower().endswith(".json"):
        with open(source, encoding="utf-8") as f:
            data = json.load(f)
        purchase = pd.DataFrame(data if isinstance(data, list) else [data])
    else:
        purchase = pd.read_csv(source)
    if len(purchase) != 1:
        raise ValueError(f"{name} must hold exactly one purchase, found {len(purchase)} rows")
    return purchase


def fill_customer(purchase: pd.DataFrame, ctx: dict):
    """
    Completes one purchase before predicting. History given in the row is kept (the company's system computes
    it at purchase time, as in test.csv). When every history column is blank:
      - returning customer (customer_id in train): their latest training purchase, moved on to this purchase:
        one more purchase, its amount added to the total spend, days since it and tenure from the dates, the
        usual gap recomputed by cleaning, and the 30/90/180/365-day counts and spends recounted from their
        training purchases;
      - new customer: the values of a first purchase (no earlier purchases, no spend, no gaps).
    Blank categoricals of a returning customer are taken from that latest purchase. Returns (row, kind, notes).
    """
    cfg = ctx["cfg"]
    id_col, date_col = cfg["data"]["group_column"], cfg["data"]["date_column"]
    missing = [col for col in (id_col, date_col) if col not in purchase.columns or purchase[col].isna().any()]
    if missing:
        raise ValueError(f"The purchase needs a value for {missing}")
    row = purchase.copy()
    needed = feature_columns(ctx["classification"]["cfg"]) + feature_columns(ctx["regression"]["cfg"])
    for col in cfg["client"]["history_columns"] + needed:
        if col not in row.columns:
            row[col] = np.nan                       # left out: imputed by the pipeline, or filled below
    row[date_col] = pd.to_datetime(row[date_col], errors="coerce")
    if row[date_col].isna().any():
        raise ValueError(f"{date_col} must be a date, e.g. 2026-08-22")
    numeric = [col for col in row.columns if col in ctx["train"] and ctx["train"][col].dtype.kind in "if"]
    for col in numeric:                             # the columns that are numbers in the training data
        number = pd.to_numeric(row[col], errors="coerce")
        if number.isna().any() and row[col].notna().any():
            raise ValueError(f"{col} must be a number, got {row[col].iloc[0]!r}")
        row[col] = number

    customer = row[id_col].iloc[0]
    returning = customer in ctx["latest"].index
    notes = []
    history = cfg["client"]["history_columns"]
    if row[history].isna().all(axis=1).iloc[0]:
        if returning:
            last = ctx["latest"].loc[customer]
            days = (row[date_col].iloc[0] - last[date_col]).days
            if days < 0:
                raise ValueError(f"The purchase is dated before this customer's latest training purchase "
                                 f"({last[date_col]:%Y-%m-%d}): give its history columns instead")
            for col in history:
                row[col] = last[col]
            # shortcut: the windows count only the purchases in train (it misses 1-4 earlier purchases for 17% of
            # its rows) and the spreads stay as of the latest purchase; give the history in the row when known
            past = ctx["train"][ctx["train"][id_col] == customer]
            for window in (30, 90, 180, 365):
                inside = past[past[date_col] >= row[date_col].iloc[0] - pd.Timedelta(days=window)]
                row[f"purchase_count_{window}d"] = float(len(inside))
                row[f"spend_{window}d"] = float(inside["Total a Pagar"].sum())
            row["prior_purchase_count"] = last["prior_purchase_count"] + 1
            row["prior_total_spend"] = last["prior_total_spend"] + last["Total a Pagar"]
            # on a first purchase cleaning puts 0 there for "no earlier purchase", not a purchase of 0
            earlier_min = last["prior_min_purchase_value"] if last["prior_purchase_count"] > 0 else np.nan
            row["prior_min_purchase_value"] = np.fmin(earlier_min, last["Total a Pagar"])
            row["prior_max_purchase_value"] = np.fmax(last["prior_max_purchase_value"], last["Total a Pagar"])
            row["days_since_previous_purchase"] = days
            row["customer_tenure_days"] = last["customer_tenure_days"] + days
            row["prior_mean_gap_days"] = np.nan       # recomputed exactly by cleaning (recover_gap_identity)
            notes.append(f"History filled from their latest purchase in the training data "
                         f"({last[date_col]:%Y-%m-%d}).")
        else:
            no_history = ["customer_tenure_days", "prior_purchase_count", "prior_total_spend"] + \
                         [col for col in history if col.startswith(("purchase_count_", "spend_"))]
            row[no_history] = 0.0
            notes.append("New customer: no buying history, so the forecast rests on this purchase alone. "
                         "Read it with care.")
    if returning:
        last = ctx["latest"].loc[customer]
        for col in cfg["features"]["categorical"]:
            if row[col].isna().iloc[0]:
                row[col] = last[col]
    for col in cfg["features"]["categorical"]:
        row[col] = row[col].astype(object)          # an empty column is read as numbers; the encoder expects text
    for col in ("Total Liquido", "Total a Pagar"):  # derived amounts (EDA 4.2); order_vs_usual reads Total a Pagar
        if col not in row.columns:
            row[col] = np.nan
    amounts = row.reindex(columns=["Total Bruto", "Total Desc_ Linha", "Total Desc_ Global", "Total Imp_"])
    row["Total Liquido"] = row["Total Liquido"].fillna(
        amounts["Total Bruto"] - amounts["Total Desc_ Linha"] - amounts["Total Desc_ Global"])
    row["Total a Pagar"] = row["Total a Pagar"].fillna(row["Total Liquido"] + amounts["Total Imp_"])
    return row, "returning" if returning else "new", notes


def predict_purchases(rows: pd.DataFrame, ctx: dict) -> list:
    """
    Predicts every row on its own (one dict each): P(return) and the decision, and for expected returners the
    spend with its range and the expected 90-day value (P x spend); the reasons behind each prediction (base
    value + SHAP factors = the prediction) and the segment with its action.
    """
    cfg, clf, reg = ctx["cfg"], ctx["classification"], ctx["regression"]
    rows = join_clientes(clean(rows, cfg), cfg)
    X_clf = split_xyg(rows, clf["cfg"], "classification")[0]
    X_reg = split_xyg(rows, reg["cfg"], "regression")[0]
    preds = predict_both(clf["model"], reg["model"], X_clf, X_reg, clf["meta"]["threshold"])
    returns = preds["decision"].to_numpy() == 1
    clf_shap = shap_values(clf, X_clf)
    reg_shap = shap_values(reg, X_reg[returns]) if returns.any() else None
    k = cfg["explain"]["top_factors"]
    low, high = spend_range(preds["spend"].to_numpy(), ctx["interval"]["halfwidth"])

    results, j = [], 0
    for i in range(len(rows)):
        p, decision, spend = float(preds["proba"].iloc[i]), int(preds["decision"].iloc[i]), preds["spend"].iloc[i]
        return_factors = top_factors(clf_shap[i], k)
        result = {
            "id": plain_id(rows[cfg["data"]["id_column"]].iloc[i]) if cfg["data"]["id_column"] in rows else None,
            "customer_id": plain_id(rows[cfg["data"]["group_column"]].iloc[i]),
            "probability": p, "decision": decision, "threshold": clf["meta"]["threshold"],
            "spend": None, "spend_range": None, "range_coverage": None, "expected_value": None,
            "return_base": float(clf_shap.base_values[i]), "return_factors": return_factors,
            "spend_base": None, "spend_factors": None,
        }
        if decision == 1:
            result.update(spend=float(spend), spend_range=[float(low[i]), float(high[i])],
                          range_coverage=size_coverage(float(spend), ctx["interval"]["by_size"]),
                          expected_value=p * float(spend), spend_base=float(reg_shap.base_values[j]),
                          spend_factors=top_factors(reg_shap[j], k))
            j += 1
        result["segment"] = segment(rows["prior_purchase_count"].iloc[i], decision, spend, ctx)
        result["action"] = _SEGMENTS[result["segment"]]
        lowering = [name for name, _, value in return_factors[:-1] if value < 0]
        history_known = result["segment"] != "welcome"     # a new customer's low history is not a reason to act on
        result["advice"] = _DRIVER_ADVICE.get(lowering[0]) if lowering and history_known else None
        results.append(result)
    return results


def plain_id(value):
    """An id as JSON can hold it (numpy integers become int)."""
    return value.item() if hasattr(value, "item") else value


def print_factors(title: str, base: float, factors: list, unit):
    """One explanation as text: the starting point, each reason with its push up (+) or down (-), the result."""
    print(f"\n{title} (starting from the average {unit(base)}):")
    for name, value, push in factors:
        shown = "" if value is None else f" = {value:,.2f}" if isinstance(value, float) else f" = {value}"
        print(f"  {'+' if push >= 0 else '-'}{unit(abs(push)):>8}  {name}{shown}")
    print(f"  = {unit(base + sum(push for _, _, push in factors))}")


def run_client(cfg: dict, input_path: str):
    """`python main.py client --input <file>`: predicts one purchase and prints the result."""
    ctx = load_context(cfg)
    row, kind, notes = fill_customer(read_purchase(input_path, Path(input_path).name), ctx)
    result = predict_purchases(row, ctx)[0]
    euros = lambda value: f"€{value:,.0f}"

    print(f"\nCustomer {result['customer_id']} ({kind} customer)")
    for note in notes:
        print(f"  {note}")
    print(f"Chance of buying again within 90 days: {result['probability']:.0%} "
          f"(cut {result['threshold']:.0%}) -> {'will return' if result['decision'] else 'not expected back'}")
    if result["decision"]:
        low, high = result["spend_range"]
        print(f"Expected spend in the next 90 days: {euros(result['spend'])} "
              f"({result['range_coverage']:.0%} likely between {euros(low)} and {euros(high)}, "
              f"as for past forecasts this size); "
              f"expected value (chance x spend): {euros(result['expected_value'])}")
    print(f"Suggested action ({result['segment'].replace('_', ' ')}): {result['action']}")
    if result["advice"]:
        print(f"  {result['advice']}")
    print_factors("Why this chance", result["return_base"], result["return_factors"],
                  lambda value: f"{100 * value:.1f}%")
    if result["decision"]:
        print_factors("Why this spend", result["spend_base"], result["spend_factors"], euros)
