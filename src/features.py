"""
Engineered and binned features: the Pipeline's "features" step.

To add a feature: write a function that takes the DataFrame and returns one numeric Series, add it to
`_FEATURES` with the raw columns it reads, and list its name in `features.engineered` in config.yaml.
Every function uses only the row's own columns (no groupby), so it is safe on test and client input.

To bin a feature: list it under `features.binning` in config.yaml, with fixed edges (`fixed`) or edges
learned on each training fold (`learned`). It adds a `<feature>_bin` column next to the original.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def _ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """numerator / denominator, NaN where the denominator is 0 or missing (never inf)."""
    return numerator / denominator.replace(0, np.nan)

TARGET_WINDOW_DAYS = 90                   # the target looks 90 days ahead of the purchase (fixed by the brief)


def _dates(df: pd.DataFrame) -> pd.Series:
    """The purchase date as a datetime (cleaning already converts it; this also covers raw client input)."""
    return pd.to_datetime(df["purchase_date"], errors="coerce")


def _window_has_month(df: pd.DataFrame, month: int) -> pd.Series:
    """1 if any day of the target window (the 90 days after the purchase) falls in `month`. NaN without a date."""
    dates = _dates(df)
    days_in_window = [dates + pd.Timedelta(days=k) for k in range(1, TARGET_WINDOW_DAYS + 1)]
    has_month = pd.concat([(day.dt.month == month) for day in days_in_window], axis=1).any(axis=1)
    return has_month.astype(float).where(dates.notna())


# -------------------------- Feature Definitions --------------------------

# Rhythm
def recency_ratio(df: pd.DataFrame) -> pd.Series:
    """Days since the previous purchase / the customer's usual gap: > 1 means late compared with their own rhythm."""
    return _ratio(df["days_since_previous_purchase"], df["prior_mean_gap_days"])


def gap_regularity(df: pd.DataFrame) -> pd.Series:
    """Spread of the gaps / their mean: regular buyers (low values) are easier to predict."""
    return _ratio(df["prior_std_gap_days"], df["prior_mean_gap_days"])


# Rates and trends
def spend_per_tenure_day(df: pd.DataFrame) -> pd.Series:
    """All-time spend per day as a customer: a rate, so it doesn't grow with tenure. NaN on day 0."""
    return _ratio(df["prior_total_spend"], df["customer_tenure_days"])


def spend_90d_momentum(df: pd.DataFrame) -> pd.Series:
    """Spend in the last 90 days minus spend in the 90 days before: growing (> 0) or fading (< 0) interest."""
    return df["spend_90d"] - (df["spend_180d"] - df["spend_90d"])


def count_trend_90d(df: pd.DataFrame) -> pd.Series:
    """Purchases in the last 90 days minus purchases in the 90 days before: the same trend, in visits."""
    return df["purchase_count_90d"] - (df["purchase_count_180d"] - df["purchase_count_90d"])


# This purchase
def order_vs_usual(df: pd.DataFrame) -> pd.Series:
    """
    This order / the customer's average order: a big order may mean stocking up, so a longer wait until the
    next one. Uses "Total a Pagar", the amount the prior spend columns add up, and computes the average as
    total / count because prior_mean_purchase_value has sign-flipped values. NaN on a first purchase.
    """
    return _ratio(df["Total a Pagar"], _ratio(df["prior_total_spend"], df["prior_purchase_count"]))


def discount_share(df: pd.DataFrame) -> pd.Series:
    """Share of the gross amount given as discount: discount-driven buyers may behave differently."""
    return _ratio(df["Total Desc_ Linha"] + df["Total Desc_ Global"], df["Total Bruto"])


def cost_is_zero(df: pd.DataFrame) -> pd.Series:
    """
    1 if the cost is exactly 0 (7.5% of train). For the linear regressor: a 0 cost is a different kind of invoice
    (cost not recorded, or a service; EDA 11.3), not the cheapest possible purchase, but Lasso puts `Custo` on one
    straight line, so this flag gives those rows an effect of their own. Trees can split 0 off without it.
    Tested on the regressor and not used: it made Lasso worse (docs/final_model_decision.md).
    """
    return (df["Custo"] == 0).astype(float).where(df["Custo"].notna())


# Calendar
def month(df: pd.DataFrame) -> pd.Series:
    """Month of the purchase (1-12): seasonality."""
    return _dates(df).dt.month.astype(float)


def end_of_month(df: pd.DataFrame) -> pd.Series:
    """1 if bought on day 25 or later: paydays and monthly restocking."""
    return (_dates(df).dt.day >= 25).astype(float).where(_dates(df).notna())


def window_has_august(df: pd.DataFrame) -> pd.Series:
    """1 if the 90-day target window includes August: summer holidays may slow purchases."""
    return _window_has_month(df, 8)


def window_has_december(df: pd.DataFrame) -> pd.Series:
    """1 if the 90-day target window includes December: holiday-season rush or closures."""
    return _window_has_month(df, 12)


# name: (function, raw columns it reads). The columns are loaded even if they are not features themselves.
_FEATURES = {
    "recency_ratio": (recency_ratio, ["days_since_previous_purchase", "prior_mean_gap_days"]),
    "gap_regularity": (gap_regularity, ["prior_std_gap_days", "prior_mean_gap_days"]),
    "spend_per_tenure_day": (spend_per_tenure_day, ["prior_total_spend", "customer_tenure_days"]),
    "spend_90d_momentum": (spend_90d_momentum, ["spend_90d", "spend_180d"]),
    "count_trend_90d": (count_trend_90d, ["purchase_count_90d", "purchase_count_180d"]),
    "order_vs_usual": (order_vs_usual, ["Total a Pagar", "prior_total_spend", "prior_purchase_count"]),
    "discount_share": (discount_share, ["Total Desc_ Linha", "Total Desc_ Global", "Total Bruto"]),
    "cost_is_zero": (cost_is_zero, ["Custo"]),
    "month": (month, ["purchase_date"]),
    "end_of_month": (end_of_month, ["purchase_date"]),
    "window_has_august": (window_has_august, ["purchase_date"]),
    "window_has_december": (window_has_december, ["purchase_date"]),
}


def engineered_names(cfg: dict) -> list:
    """The configured engineered features; an empty list when every line is commented out (YAML reads null)."""
    return list(cfg["features"].get("engineered") or [])


# -------------------------- Binning --------------------------

def binning_settings(cfg: dict) -> dict:
    """`features.binning` with defaults, so a missing block or fully commented-out lists mean no bins."""
    binning = cfg["features"].get("binning") or {}
    return {
        "fixed": dict(binning.get("fixed") or {}),
        "learned": list(binning.get("learned") or []),
        "n_bins": binning.get("n_bins", 6),
        "encode": binning.get("encode", "ordinal"),
    }


def bin_name(source: str) -> str:
    """Name of the binned version of `source`."""
    return f"{source}_bin"


def binned_names(cfg: dict) -> list:
    """The `<feature>_bin` columns the configured binning adds: fixed ones first, then learned ones."""
    binning = binning_settings(cfg)
    return [bin_name(source) for source in list(binning["fixed"]) + binning["learned"]]


def check_feature_names(names: list):
    """Fails early, listing the options, if a configured feature isn't in `_FEATURES`."""
    unknown = [name for name in names if name not in _FEATURES]
    if unknown:
        raise ValueError(f"Unknown engineered features: {unknown}. Options: {list(_FEATURES)}")


def check_binning(fixed: dict, learned: list):
    """Fails early if a feature is binned twice or its fixed edges are not strictly increasing."""
    twice = [source for source in learned if source in fixed]
    if twice:
        raise ValueError(f"Binned both with fixed and learned edges: {twice}. Pick one.")
    for source, edges in fixed.items():
        if len(edges) == 0 or any(a >= b for a, b in zip(edges, edges[1:])):
            raise ValueError(f"Fixed edges of {source} must be a non-empty, strictly increasing list: {edges}")


def _inputs_of(name: str) -> list:
    """The raw columns needed for `name`: its inputs if it is an engineered feature, else the column itself."""
    return _FEATURES[name][1] if name in _FEATURES else [name]


def engineered_inputs(cfg: dict) -> list:
    """The raw columns the configured engineered features and bins read, in order, without repeats."""
    names = engineered_names(cfg)
    check_feature_names(names)
    binning = binning_settings(cfg)
    check_binning(binning["fixed"], binning["learned"])
    sources = list(binning["fixed"]) + binning["learned"]
    return list(dict.fromkeys(col for name in names + sources for col in _inputs_of(name)))


def quantile_edges(values: pd.Series, n_bins: int) -> list:
    """
    Inner edges that split `values` into about n_bins equal-sized groups (fewer when many values repeat,
    e.g. counts). Missing values are ignored; the lowest and highest groups are open-ended, so later or
    test values beyond the training range still fall in a group.
    """
    values = pd.Series(values).dropna()
    if values.empty:
        return []
    edges = np.unique(values.quantile(np.linspace(0, 1, n_bins + 1)).to_numpy())
    return [float(edge) for edge in edges[1:-1]]


def apply_bins(values: pd.Series, edges: list) -> pd.Series:
    """
    Group number of each value: 0 below the first edge, 1 from the first edge (inclusive) up to the second, ...
    Missing values get their own group, -1.
    """
    groups = np.digitize(values.to_numpy(dtype=float), edges, right=False).astype(float)
    return pd.Series(groups, index=values.index).where(values.notna(), -1.0)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Adds the `engineered` features and the binned features, and returns only `keep` + `engineered` + bins,
    so raw columns that were loaded just to compute a feature don't reach the model. The only thing it
    learns is the edges of the `bins_learned` features, on the rows it is fitted on (each training fold).
    """

    def __init__(self, engineered: list, keep: list, bins_fixed: dict = None, bins_learned: list = None,
                 n_bins: int = 6):
        self.engineered = engineered      # names in _FEATURES
        self.keep = keep                  # raw columns that are features themselves
        self.bins_fixed = bins_fixed      # feature: inner edges, chosen by hand
        self.bins_learned = bins_learned  # features whose edges are n_bins quantiles of the training rows
        self.n_bins = n_bins

    def _sources(self) -> list:
        return list(self.bins_fixed or {}) + list(self.bins_learned or [])

    def _add_engineered(self, X) -> pd.DataFrame:
        """X plus the engineered features, and any engineered feature a bin needs even if not listed."""
        out = X.copy()
        helpers = [name for name in self._sources() if name in _FEATURES and name not in self.engineered]
        for name in list(self.engineered) + helpers:
            out[name] = _FEATURES[name][0](out)
        return out

    def _bin_names(self) -> list:
        return [bin_name(source) for source in self.bin_edges_]

    def fit(self, X, y=None):
        check_feature_names(self.engineered)
        check_binning(self.bins_fixed or {}, self.bins_learned or [])
        unknown = [source for source in self._sources() if source not in _FEATURES and source not in X.columns]
        if unknown:
            raise ValueError(f"Binned features that are neither raw columns nor in _FEATURES: {unknown}")
        new_names = list(self.engineered) + [bin_name(source) for source in self._sources()]
        clashes = [name for name in new_names if name in self.keep]
        if clashes:
            raise ValueError(f"Engineered or binned features named like raw columns: {clashes}")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        full = self._add_engineered(X)
        self.bin_edges_ = {source: [float(edge) for edge in edges] for source, edges in (self.bins_fixed or {}).items()}
        for source in self.bins_learned or []:
            self.bin_edges_[source] = quantile_edges(full[source], self.n_bins)
        return self

    def transform(self, X):
        out = self._add_engineered(X)
        for source, edges in self.bin_edges_.items():
            out[bin_name(source)] = apply_bins(out[source], edges)
        return out[list(self.keep) + list(self.engineered) + self._bin_names()]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(list(self.keep) + list(self.engineered) + self._bin_names(), dtype=object)


def build_feature_step(cfg: dict) -> FeatureEngineer:
    """The "features" step: configured raw columns kept, engineered and binned features added."""
    features = cfg["features"]
    keep = features["numeric"] + features["categorical"] + cfg["data"]["clientes_columns"]
    binning = binning_settings(cfg)
    return FeatureEngineer(engineered=engineered_names(cfg), keep=keep, bins_fixed=binning["fixed"],
                           bins_learned=binning["learned"], n_bins=binning["n_bins"])
