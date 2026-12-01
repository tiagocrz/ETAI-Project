"""
Structural gaps, imputation, encoding and scaling: the Pipeline's "structural" and "prep" steps.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler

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


def build_structural_step(cfg: dict):
    """The Pipeline step that handles structural gaps, as named in `preprocessing.structural_gaps`."""
    prep_cfg = cfg["preprocessing"]
    if prep_cfg["structural_gaps"] == "keep_nan" and prep_cfg["numeric_imputer"] != "none":
        raise ValueError("structural_gaps 'keep_nan' needs numeric_imputer 'none': an imputer would fill the "
                         "structural gaps too (e.g. a first purchase would get the median days since the "
                         "previous one). Use 'constant_with_flags' for models that need an imputer.")
    return _STRUCTURAL_GAPS[prep_cfg["structural_gaps"]](prep_cfg)


def build_preprocessor(cfg: dict) -> ColumnTransformer:
    """Numeric columns: impute, then scale. Categorical columns: impute, then encode."""
    prep_cfg = cfg["preprocessing"]
    numeric_columns = list(cfg["features"]["numeric"])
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
    ])
