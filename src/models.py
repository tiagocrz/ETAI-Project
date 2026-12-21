"""Model registry and the full Pipeline: features -> structural -> prep -> select -> model."""
import inspect

import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier, GradientBoostingRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import ElasticNet, Lasso, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

from src.features import build_feature_step
from src.preprocessing import build_preprocessor, build_structural_step
from src.selection import build_selector


def _svm(**params):
    """
    RBF-kernel SVC with probabilities: SVC only gives scores, so CalibratedClassifierCV maps them to P(return)
    with a sigmoid fitted on an internal 5-fold CV of the training rows (what scikit-learn recommends since
    SVC's `probability` option was deprecated in 1.9). Its params are set as `estimator__<name>`.
    """
    return CalibratedClassifierCV(SVC(**params), method="sigmoid", ensemble=False)


_MODELS = {
    "classification": {
        "dummy": DummyClassifier,                                  # baseline: predicts the class shares
        "logistic_regression": LogisticRegression,
        "naive_bayes": GaussianNB,
        "svm": _svm,
        "decision_tree": DecisionTreeClassifier,
        "random_forest": RandomForestClassifier,
        "adaboost": AdaBoostClassifier,                            # boosted stumps by default
        "gradient_boosting": GradientBoostingClassifier,
        "hist_gradient_boosting": HistGradientBoostingClassifier,  # faster: bins features into histograms
        "xgboost": XGBClassifier,
        "lightgbm": LGBMClassifier,
        "catboost": CatBoostClassifier,
    },
    "regression": {
        "dummy": DummyRegressor,                                   # baseline: predicts the training mean
        "ridge": Ridge,
        "lasso": Lasso,
        "elastic_net": ElasticNet,
        "svr": SVR,                                                # RBF kernel by default
        "decision_tree": DecisionTreeRegressor,
        "random_forest": RandomForestRegressor,
        "gradient_boosting": GradientBoostingRegressor,
        "hist_gradient_boosting": HistGradientBoostingRegressor,
        "xgboost": XGBRegressor,
        "lightgbm": LGBMRegressor,
        "catboost": CatBoostRegressor,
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


def _takes_seed(model) -> bool:
    """
    Whether the model has a random_state. Checks get_params (XGBoost takes it through **kwargs) and the
    constructor (CatBoost lists only the params that were set in get_params).
    """
    return "random_state" in model.get_params() or "random_state" in inspect.signature(type(model)).parameters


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
    if _takes_seed(model):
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
