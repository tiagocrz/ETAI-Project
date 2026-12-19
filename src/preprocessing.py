"""
Structural gaps, skew transform, imputation, encoding and scaling: the Pipeline's "structural" and "prep" steps.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (IterativeImputer is still experimental)
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (MinMaxScaler, OneHotEncoder, OrdinalEncoder, PowerTransformer, RobustScaler,
                                   StandardScaler)

from src.features import binned_names, binning_settings, engineered_names

FLAG_COLUMNS = ["is_first_purchase", "no_prior_gap"]


class StructuralGapFiller(BaseEstimator, TransformerMixin):
    """
    For models that can't handle NaN (EDA 6.1). A history value that doesn't exist yet (too few prior
    purchases) gets `fill_value`, and two flags mark those rows so the model can't mistake the fill
    for a real value. Learns nothing; the ~3% random gaps are left for the imputer.
    """

    def __init__(self, min_prior: dict, fill_value: float = -1.0):
        self.min_prior = min_prior        # column: fewest prior purchases for the value to exist
        self.fill_value = fill_value

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        out = X.copy()
        count = out["prior_purchase_count"]
        for col, needed in self.min_prior.items():
            out.loc[out[col].isna() & (count < needed), col] = self.fill_value
        out["is_first_purchase"] = (count == 0).astype(float)
        out["no_prior_gap"] = (count < 2).astype(float)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray(list(self.feature_names_in_) + FLAG_COLUMNS, dtype=object)


# How structural gaps reach the model (config: preprocessing.structural_gaps).
_STRUCTURAL_GAPS = {
    "keep_nan": lambda prep_cfg: "passthrough",   # for models that handle NaN natively
    "constant_with_flags": lambda prep_cfg: StructuralGapFiller(prep_cfg["structural_gap_min_prior"],
                                                                prep_cfg["structural_fill_value"]),
}
# Skewed columns (EDA 7.4), for models that use coefficients or distances. Yeo-Johnson fits one lambda per
# column, keeps NaN as NaN (so it can run before the imputer) and accepts the structural -1. Scaling stays
# with the scaler, hence standardize=False.
_TRANSFORMS = {
    "none": lambda: "passthrough",
    "yeo_johnson": lambda: PowerTransformer(method="yeo-johnson", standardize=False),
}
# The ~3% MCAR gaps and the values blanked in cleaning (EDA 9). Each entry takes the seed. "iterative" predicts
# each column with gaps from all the other numeric columns; in EDA 9.2 it guessed hidden values with 21-46% of
# the median's error, so it is the choice for models that can't handle NaN.
_NUMERIC_IMPUTERS = {
    "iterative": lambda seed: IterativeImputer(random_state=seed),
    "median": lambda seed: SimpleImputer(strategy="median"),
    "mean": lambda seed: SimpleImputer(strategy="mean"),
    "none": lambda seed: "passthrough",           # leaves NaN for models that handle it natively
}
_SCALERS = {
    "none": lambda: "passthrough",
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
}
# Both tolerate categories never seen in training (test has new commercial zones).
# TODO: add "target" (TargetEncoder) once it uses group-aware internal folds.
_ENCODERS = {
    "onehot": lambda: OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": lambda: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
}
# How the <feature>_bin columns reach the model (config: features.binning.encode). ordinal: one ordered number
# per bin, scaled like the numeric columns, which trees can use as is. onehot: one 0/1 column per bin, which a
# linear model needs to use a non-monotonic shape (e.g. the U-shape of spend_90d_momentum).
_BIN_ENCODINGS = {
    "ordinal": lambda prep_cfg: _SCALERS[prep_cfg["scaler"]](),
    "onehot": lambda prep_cfg: OneHotEncoder(handle_unknown="ignore", sparse_output=False),
}


def build_structural_step(cfg: dict):
    """
    The Pipeline step that handles structural gaps, as named in `preprocessing.structural_gaps`. Only the
    gap columns that reach the model get filled: raw columns in `features.numeric` and engineered features in
    `features.engineered` (e.g. recency_ratio, empty without a usual gap). A column used only through its bin
    keeps its gap, which its bin puts in the missing group.
    """
    numeric = cfg["features"]["numeric"] + engineered_names(cfg)
    prep_cfg = dict(cfg["preprocessing"])
    prep_cfg["structural_gap_min_prior"] = {col: needed for col, needed in prep_cfg["structural_gap_min_prior"].items()
                                            if col in numeric}
    if prep_cfg["structural_gaps"] == "constant_with_flags" and "prior_purchase_count" not in numeric:
        raise ValueError("structural_gaps 'constant_with_flags' needs prior_purchase_count (it decides which "
                         "rows have a gap and sets the flags): keep it in features.numeric, or use 'keep_nan'.")
    if prep_cfg["structural_gaps"] == "keep_nan" and prep_cfg["numeric_imputer"] != "none":
        raise ValueError("structural_gaps 'keep_nan' needs numeric_imputer 'none': an imputer would fill the "
                         "structural gaps too (e.g. a first purchase would get the median days since the "
                         "previous one). Use 'constant_with_flags' for models that need an imputer.")
    if prep_cfg["structural_gaps"] == "keep_nan" and cfg["selection"]["type"] == "rfe":
        raise ValueError("structural_gaps 'keep_nan' leaves NaN, which the rfe selector's linear model can't take. "
                         "Use selection.type 'vote' or 'passthrough', or 'constant_with_flags'.")
    return _STRUCTURAL_GAPS[prep_cfg["structural_gaps"]](prep_cfg)


def build_transform_step(prep_cfg: dict, numeric_columns: list) -> ColumnTransformer:
    """
    `numeric_transform` on the skewed columns (`transform_columns`, EDA 7.4); the other numeric columns
    pass through unchanged. All numeric columns stay in one block, so the imputer after it sees every
    one of them (EDA 9.2: without customer_tenure_days, days since previous purchase is guessed worse).
    """
    skewed = prep_cfg["transform_columns"]
    not_numeric = [c for c in skewed if c not in numeric_columns]
    if not_numeric:
        raise ValueError(f"transform_columns must be numeric features; not found: {not_numeric}. "
                         "Remove them from preprocessing.transform_columns in the config.")
    return ColumnTransformer([("skewed", _TRANSFORMS[prep_cfg["numeric_transform"]](), skewed)],
                             remainder="passthrough", verbose_feature_names_out=False)


def build_preprocessor(cfg: dict) -> ColumnTransformer:
    """
    Numeric columns: transform the skewed ones, then impute (on the transformed scale), then scale.
    Categorical columns: impute, then encode.
    Binned columns: encoded as `features.binning.encode` says (they are never missing: a missing value has
    its own bin, -1).
    """
    prep_cfg = cfg["preprocessing"]
    numeric_columns = cfg["features"]["numeric"] + engineered_names(cfg)  # engineered ones are numeric
    if prep_cfg["structural_gaps"] == "constant_with_flags":
        numeric_columns += FLAG_COLUMNS
    numeric_pipeline = Pipeline([
        ("transform", build_transform_step(prep_cfg, numeric_columns)),
        ("impute", _NUMERIC_IMPUTERS[prep_cfg["numeric_imputer"]](cfg["seed"])),
        ("scale", _SCALERS[prep_cfg["scaler"]]()),
    ])
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy=prep_cfg["categorical_imputer"])),
        ("encode", _ENCODERS[prep_cfg["encoder"]]()),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, cfg["features"]["categorical"] + cfg["data"]["clientes_columns"]),
        ("bins", _BIN_ENCODINGS[binning_settings(cfg)["encode"]](prep_cfg), binned_names(cfg)),
    ])
