"""Model registry and the full Pipeline: features -> structural -> prep -> select -> model."""
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor, HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline

from src.features import build_feature_step
from src.preprocessing import build_preprocessor, build_structural_step
from src.selection import build_selector


# XGBoost and LightGBM are imported only when chosen, so the rest of the pipeline runs without them installed.
def _xgboost(**params):
    from xgboost import XGBRegressor
    return XGBRegressor(**params)


def _lightgbm(**params):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(**params)


_MODELS = {
    "classification": {
        "dummy": DummyClassifier,
        "random_forest": RandomForestClassifier,
        "logistic_regression": LogisticRegression,
        "gradient_boosting": GradientBoostingClassifier,
        "hist_gradient_boosting": HistGradientBoostingClassifier,  # faster: bins features into histograms
    },
    "regression": {
        "dummy": DummyRegressor,                                   # baseline: predicts the training mean
        "ridge": Ridge,
        "random_forest": RandomForestRegressor,
        "gradient_boosting": GradientBoostingRegressor,
        "hist_gradient_boosting": HistGradientBoostingRegressor,
        "xgboost": _xgboost,
        "lightgbm": _lightgbm,
    },
}

# Regression only (config: models.regression.target_transform). log1p: the model learns log(1 + spend), which
# is much less skewed, and predictions are turned back into euros, so every score is still on the euro scale.
_TARGET_TRANSFORMS = {
    "none": None,
    "log1p": (np.log1p, np.expm1),
}


def target_transform(task: str, cfg: dict):
    """The (function, inverse) pair of `models.regression.target_transform`, or None (also for classification)."""
    if task != "regression":
        return None
    name = cfg["models"]["regression"].get("target_transform") or "none"
    if name not in _TARGET_TRANSFORMS:
        raise ValueError(f"Unknown models.regression.target_transform: {name}. Options: {list(_TARGET_TRANSFORMS)}")
    return _TARGET_TRANSFORMS[name]


def model_param_prefix(task: str, cfg: dict) -> str:
    """How the model's params are named in the Pipeline: inside the target transform they sit one level deeper."""
    return "model__regressor__" if target_transform(task, cfg) else "model__"


def build_model(task: str, cfg: dict):
    """
    Builds the model named in `cfg["models"][task]["type"]` with its own entry of `params` (keyed by model
    type, so switching type needs no other edit), seeded with `cfg["seed"]` when it takes one. For regression
    with a target transform, the model is wrapped in a TransformedTargetRegressor (after seeding, because the
    wrapper would hide `random_state` one level down).
    """
    model_cfg = cfg["models"][task]
    model_type = model_cfg["type"]
    if model_type not in _MODELS[task]:
        raise ValueError(f"Unknown {task} model: {model_type}. Options: {list(_MODELS[task])}")
    params = (model_cfg.get("params") or {}).get(model_type) or {}
    model = _MODELS[task][model_type](**params)
    if "random_state" in model.get_params():
        model.set_params(random_state=cfg["seed"])
    transform = target_transform(task, cfg)
    if transform:
        func, inverse_func = transform
        model = TransformedTargetRegressor(regressor=model, func=func, inverse_func=inverse_func)
    return model


def build_pipeline(task: str, cfg: dict, memory=None) -> Pipeline:
    """
    Everything learned lives in this one Pipeline, so each CV fold re-fits all of it and the
    saved model is the whole recipe. `memory` (a folder, or None) caches the fitted steps before the
    model, so tuning trials that share them do not refit them.
    """
    return Pipeline([
        ("features", build_feature_step(cfg)),
        ("structural", build_structural_step(cfg)),
        ("prep", build_preprocessor(cfg)),
        ("select", build_selector(cfg, task)),
        ("model", build_model(task, cfg)),
    ], memory=memory)
