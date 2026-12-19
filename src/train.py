"""
Training: one flow, with the time-ordered splitter of `cv.strategy`. Nested CV of the "tune + threshold +
fit" procedure, final tuning on all rows (or the last `cv.window_years`), refit, save the model and a run
record.
"""
import hashlib
import json
import shutil
import tempfile
from datetime import datetime

import joblib

from src.cleaning import clean, drop_duplicate_rows, drop_empty_rows
from src.data import ROOT, join_clientes, load_raw, regression_rows, split_xyg
from src.evaluate import build_scorers, display_score, nested_cross_validate, save_run, summarize_folds
from src.models import build_pipeline
from src.splitting import build_cv, describe_window, window_rows
from src.tuning import fit_final, tune_pipeline, unwrap_pipeline


def config_hash(cfg: dict) -> str:
    """Short hash of the merged config, so every saved model can be traced to its exact settings."""
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]


def load_training_data(cfg: dict, task: str):
    """
    Loads, cleans and de-duplicates train.csv and drops the rows with no features at all; for regression,
    keeps only the rows `regression_rows` allows. Returns (X, y, groups, dates); the purchase dates are only
    used by the time split and never enter X.
    """
    df = load_raw(cfg, "train_file")
    df = clean(df, cfg)
    df = drop_duplicate_rows(df, cfg["data"]["id_column"])
    df = drop_empty_rows(df, cfg["features"]["numeric"] + cfg["features"]["categorical"])
    df = join_clientes(df, cfg)
    if task == "regression":
        df = df[print_regression_rows(df, cfg)]
    X, y, groups = split_xyg(df, cfg, task)
    return X, y, groups, df[cfg["data"]["date_column"]]


def print_regression_rows(df, cfg: dict):
    """Returns the `regression_rows` mask and prints how many returners it keeps and why it drops the rest."""
    keep = regression_rows(df, cfg)
    targets = cfg["data"]["targets"]
    returned = df[targets["classification"]] == 1
    no_spend = returned & df[targets["regression"]].isna()
    late = returned & ~no_spend & ~keep
    print(f"Regression rows: {keep.sum()} of {returned.sum()} returners ({no_spend.sum()} without spend, "
          f"{late.sum()} more within {cfg['data']['regression_drop_last_days']} days of the last training date)")
    return keep


def print_scores(scores: dict, title: str):
    print(title)
    for name, s in scores.items():
        shown, mean = display_score(name, s["mean"])
        print(f"  {shown:<24s} {mean:.3f} ± {s['std']:.3f}")


def write_json(obj: dict, path):
    """Writes `obj` as indented JSON, creating the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    print(f"Saved {path}")


def save_model(pipeline, meta: dict, task: str, cfg: dict):
    """Saves models_dir/<task>.joblib and models_dir/<task>_meta.json."""
    models_dir = ROOT / cfg["output"]["models_dir"]
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, models_dir / f"{task}.joblib")
    print(f"Saved {models_dir / f'{task}.joblib'}")
    write_json(meta, models_dir / f"{task}_meta.json")


def describe_cv(cfg: dict) -> str:
    """One line naming the CV scheme of this run, for the printed output."""
    cv = cfg["cv"]
    inner = cv.get("inner_n_splits") or cv["n_splits"]
    text = f"{cv['strategy']}, {cv['n_splits']} outer x {inner} inner folds"
    text += f", {cv['time_gap_days']}-day gap" if cv["time_gap"] else ", no gap"
    return text + ", " + describe_window(cv.get("window_years"))


def train(task: str, cfg: dict):
    """
    Trains from scratch on all labelled rows (no holdout), with the splitter of `cv.strategy`:
      1. nested CV estimates the whole procedure without optimization bias: each outer fold tunes the
         params and the decision threshold on its training part only (the inner loop uses the same
         strategy) and scores the result on its validation part;
      2. the search runs once more to pick the final params, on all rows, or with a sliding window
         (`cv.window_years`) only on the last W years, the same rule every CV fold follows;
      3. the final model is refit on those rows (classification: with its threshold) and saved, with a run
         record that later comparisons (`python main.py compare`) read.
    `cfg` is the task's config (main.py merges `task_overrides[task]` in). Regression trains only on the rows
    `regression_rows` keeps, so its CV folds and scores are about customers who actually returned.
    """
    X, y, groups, dates = load_training_data(cfg, task)
    memory = tempfile.mkdtemp(prefix="pipeline_cache_")  # caches the fitted prep steps for this run only
    scorers = build_scorers(cfg["cv"]["metrics"][task])
    outer_cv, inner_cv = build_cv(cfg, dates, "outer"), build_cv(cfg, dates, "inner")
    model_type = cfg["models"][task]["type"]
    tuning_text = f"{cfg['tuning']['n_trials']} trials per search" if cfg["tuning"]["enabled"] else "no tuning"

    print(f"Nested CV of {model_type} ({describe_cv(cfg)}, {tuning_text}):")
    fold_scores, oof, folds_id = nested_cross_validate(task, cfg, X, y, groups, outer_cv, inner_cv, scorers, dates,
                                                  memory)
    print(fold_scores.round(3).to_string(index=False))
    cv_scores = summarize_folds(fold_scores, scorers)
    print_scores(cv_scores, f"{model_type}, nested CV (mean ± std over outer folds):")

    window = cfg["cv"].get("window_years")
    keep = window_rows(cfg, dates)
    X_fit, y_fit, g_fit = X[keep], y[keep], groups[keep]
    rows_text = f"the last {window} years ({len(X_fit)} rows)" if window else "all rows"
    best_params, tuning_score = tune_pipeline(task, cfg, X_fit, y_fit, g_fit, inner_cv, memory)
    print(f"Final params (searched on {rows_text}): {best_params}")
    model, threshold, threshold_score = fit_final(task, build_pipeline(task, cfg, memory).set_params(**best_params),
                                                  cfg, X_fit, y_fit, g_fit, inner_cv)
    if task == "classification":
        print(f"Decision threshold ({cfg['threshold']['method']}): {threshold:.3f}"
              + ("" if threshold_score is None else f", {cfg['threshold']['metric']} {threshold_score:.3f} on inner CV")
              + f". All-positive baseline F1: {2 * y_fit.mean() / (1 + y_fit.mean()):.3f}")

    pipeline = unwrap_pipeline(model)
    print(f"Feature selection ({cfg['selection']['type']}): the final model keeps "
          f"{len(pipeline[:-1].get_feature_names_out())} columns")
    pipeline.set_params(memory=None)  # the saved model must not point to the temporary cache

    run = {
        "task": task,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "config_hash": config_hash(cfg),
        "model_type": model_type,
        "cv_strategy": cfg["cv"]["strategy"],
        "time_gap": cfg["cv"]["time_gap"],
        "window_years": window,                     # None = expanding window
        "folds_id": folds_id,                       # identical only for runs on the same validation folds
        "best_params": best_params,
        "threshold": threshold,
        "cv_scores": cv_scores,                     # nested CV: the honest estimate
        "folds": fold_scores.to_dict("records"),
        # out-of-fold predictions, column by column ({"row": [...], "y_pred": [...], ...}); read with pd.DataFrame
        "oof": {col: values.tolist() for col, values in oof.items()},  # tolist: plain Python numbers for JSON
    }
    meta = {
        **{key: value for key, value in run.items() if key != "oof"},  # the client and SHAP don't need them
        "config": cfg,
        "feature_names": list(pipeline[:-1].get_feature_names_out()),
        "bin_edges": pipeline.named_steps["features"].bin_edges_,  # inner edges per binned feature
        "tuning_score_optimistic": tuning_score,     # chosen on the same folds it is scored on
        "threshold_score_optimistic": threshold_score,  # same: the cut was chosen on these folds
    }
    save_model(model, meta, task, cfg)
    save_run(task, cfg, run)
    shutil.rmtree(memory, ignore_errors=True)  # delete the cache
