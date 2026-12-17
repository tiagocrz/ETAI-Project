"""
Structural gaps, imputation, encoding and scaling: the Pipeline's "structural" and "prep" steps.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler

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
_NUMERIC_IMPUTERS = {
    "median": lambda: SimpleImputer(strategy="median"),
    "mean": lambda: SimpleImputer(strategy="mean"),
    "none": lambda: "passthrough",                # leaves NaN for models that handle it natively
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
    gap columns that are features get filled: one left out of `features.numeric` never reaches the model.
    """
    numeric = cfg["features"]["numeric"]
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
    return _STRUCTURAL_GAPS[prep_cfg["structural_gaps"]](prep_cfg)


def build_preprocessor(cfg: dict) -> ColumnTransformer:
    """
    Numeric columns: impute, then scale. Categorical columns: impute, then encode. Binned columns: encoded
    as `features.binning.encode` says (they are never missing: a missing value has its own bin, -1).
    """
    prep_cfg = cfg["preprocessing"]
    numeric_columns = cfg["features"]["numeric"] + engineered_names(cfg)  # engineered ones are numeric
    if prep_cfg["structural_gaps"] == "constant_with_flags":
        numeric_columns += FLAG_COLUMNS
    numeric_pipeline = Pipeline([
        ("impute", _NUMERIC_IMPUTERS[prep_cfg["numeric_imputer"]]()),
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
