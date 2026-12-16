"""
Hyperparameter and decision-threshold tuning. Called by train.py (final model on all rows) and by nested CV in
evaluate.py.

The search is an Optuna study whose sampler is picked by `tuning.sampler`. Whatever the sampler, keep the
signature of `tune_pipeline`, its return value and the `tuning.search_spaces` config format.
"""
import numpy as np
import optuna
from sklearn.model_selection import FixedThresholdClassifier, TunedThresholdClassifierCV, cross_val_score

from src.models import build_pipeline

optuna.logging.set_verbosity(optuna.logging.WARNING)  # silences the one-line log of every trial

_GRID_FLOAT_POINTS = 5     # values tried for each float hyperparameter by the grid sampler
_GRID_MAX_POINTS = 10_000  # larger grids take too long to build; use `step` in the search space to shrink them


def _grid_values(spec: dict) -> list:
    """Every value the grid sampler tries for one hyperparameter ({type, low, high, step?} or {type, choices})."""
    if spec["type"] == "categorical":
        return list(spec["choices"])
    if spec["type"] == "int":
        return list(range(spec["low"], spec["high"] + 1, spec.get("step", 1)))
    return [float(v) for v in np.linspace(spec["low"], spec["high"], _GRID_FLOAT_POINTS)]


def _grid_sampler(space: dict, seed: int):
    """Grid over every combination of the search space; fails clearly when the grid is too large to build."""
    grid = {name: _grid_values(spec) for name, spec in space.items()}
    n_points = int(np.prod([len(values) for values in grid.values()]))
    if n_points > _GRID_MAX_POINTS:
        raise ValueError(f"The grid has {n_points:,} combinations (max {_GRID_MAX_POINTS:,}). Add a `step` to the "
                         "int ranges in tuning.search_spaces, or use another tuning.sampler.")
    return optuna.samplers.GridSampler(grid, seed=seed)


# Optuna samplers (config: tuning.sampler). `space` is the model's search space, needed only by the grid.
_SAMPLERS = {
    "tpe": lambda space, seed: optuna.samplers.TPESampler(seed=seed),          # Bayesian
    "random": lambda space, seed: optuna.samplers.RandomSampler(seed=seed),
    "grid": _grid_sampler,
}


def _suggest(trial, name: str, spec: dict):
    """Draws one value of a hyperparameter from its config spec ({type, low, high, log?} or {type, choices})."""
    if spec["type"] == "int":
        return trial.suggest_int(name, spec["low"], spec["high"], log=spec.get("log", False))
    if spec["type"] == "float":
        return trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
    if spec["type"] == "categorical":
        return trial.suggest_categorical(name, spec["choices"])
    raise ValueError(f"Unknown search-space type for {name}: {spec['type']}. Options: int, float, categorical")


def tune_pipeline(task: str, cfg: dict, X, y, groups, cv, memory=None):  ## FEATURE SELECTION
    """
    Optuna study over `cfg["tuning"]["search_spaces"][<model type>]`: `tuning.n_trials` trials, each scored
    as the mean of `tuning.metric` over `cv` (grouped by `groups`), with the sampler of `tuning.sampler`
    seeded by `cfg["seed"]`. Only the search runs here; refitting is left to the caller, so nested CV and
    the final training refit on the rows they choose.

    ## FEATURE SELECTION - INICIO
    The search space of the selector (`selection.search_spaces[<selector type>]`, e.g. min_votes of the vote
    selector) is searched together with the model's; its params come back as "select__<name>".
    `memory` is the pipeline cache folder (see build_pipeline).
    ## FEATURE SELECTION - FIM

    Returns (best_params, best_score): params as {"model__<name>": value}, ready for
    `pipeline.set_params(**best_params)`, and the mean CV score of the best trial (optimistic, because
    the same folds chose it). With `tuning.enabled: false` or without a search space for the model,
    returns ({}, None), so the config params are used as they are.
    """
    tuning_cfg = cfg["tuning"]
    if not tuning_cfg["enabled"]:
        return {}, None
    model_type = cfg["models"][task]["type"]
    space = tuning_cfg["search_spaces"].get(model_type)
    ## FEATURE SELECTION - INICIO: junta o espaco de procura do seletor (nomes com prefixo select__)
    selection_cfg = cfg["selection"]
    selector_space = (selection_cfg.get("search_spaces") or {}).get(selection_cfg["type"]) or {}
    space = {f"model__{name}": spec for name, spec in (space or {}).items()}
    space.update({f"select__{name}": spec for name, spec in selector_space.items()})
    ## FEATURE SELECTION - FIM
    if not space:
        print(f"No search space for {model_type}: using the config params as they are.")
        return {}, None
    sampler_name = tuning_cfg["sampler"]
    if sampler_name not in _SAMPLERS:
        raise ValueError(f"Unknown tuning.sampler: {sampler_name}. Options: {list(_SAMPLERS)}")

    def objective(trial):
        params = {name: _suggest(trial, name, spec) for name, spec in space.items()}  ## FEATURE SELECTION (os nomes ja trazem o prefixo)
        candidate = build_pipeline(task, cfg, memory).set_params(**params)  ## FEATURE SELECTION
        scores = cross_val_score(candidate, X, y, groups=groups, cv=cv, scoring=tuning_cfg["metric"], n_jobs=-1)
        trial.set_user_attr("std", float(scores.std(ddof=1)))
        return scores.mean()

    study = optuna.create_study(direction="maximize", sampler=_SAMPLERS[sampler_name](space, cfg["seed"]))
    study.optimize(objective, n_trials=tuning_cfg["n_trials"])
    best_params = dict(study.best_params)  ## FEATURE SELECTION (os nomes ja trazem o prefixo)
    return best_params, float(study.best_value)


_THRESHOLDS = {
    "tuned": lambda pipeline, cfg, folds: TunedThresholdClassifierCV(
        pipeline, scoring=cfg["threshold"]["metric"], cv=folds, refit=True, n_jobs=-1),
    "fixed": lambda pipeline, cfg, folds: FixedThresholdClassifier(pipeline, threshold=cfg["threshold"]["value"]),
}


def fit_with_threshold(pipeline, cfg: dict, X, y, groups, cv):
    """
    Wraps a classification pipeline with the decision threshold of `cfg["threshold"]["method"]` and fits it:
      - tuned: each grouped fold of `cv` fits the pipeline on its training part and scores the cuts on its
        validation part, so the threshold is never chosen on rows the model was fitted on; the cut that
        maximizes `threshold.metric` is kept and the pipeline is refit on all rows given;
      - fixed: the cut is `threshold.value`.
    The wrapper's `predict` applies the cut and `predict_proba` is unchanged, so the usual scorers work.
    Returns (fitted wrapper, threshold).
    """
    method = cfg["threshold"]["method"]
    if method not in _THRESHOLDS:
        raise ValueError(f"Unknown threshold.method: {method}. Options: {list(_THRESHOLDS)}")
    folds = list(cv.split(X, y, groups))  # precomputed, so the folds stay grouped by customer (or in date order)
    model = _THRESHOLDS[method](pipeline, cfg, folds).fit(X, y)
    threshold = model.best_threshold_ if method == "tuned" else model.threshold
    return model, float(threshold)
