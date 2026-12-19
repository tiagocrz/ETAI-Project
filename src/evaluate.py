"""
Scorers, cross-validation and nested cross-validation, shared by both tasks; run records, the
scoreboard and the fold-by-fold comparison of two runs.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import fbeta_score, get_scorer, make_scorer
from sklearn.model_selection import cross_validate

from src.data import ROOT
from src.models import build_pipeline
from src.splitting import describe_window
from src.tuning import fit_final, tune_pipeline


def build_scorers(metrics: list) -> dict:
    """{name: scorer} for scikit-learn metric names, plus `fbeta_<beta>` (e.g. fbeta_2)."""
    scorers = {}
    for name in metrics:
        if name.startswith("fbeta_"):
            scorers[name] = make_scorer(fbeta_score, beta=float(name.split("_", 1)[1]), zero_division=0)
        else:
            scorers[name] = get_scorer(name)
    return scorers


def display_score(name: str, value: float):
    """
    (name, value) as printed: scikit-learn negates error metrics so that higher is always better
    (neg_root_mean_squared_error = -RMSE); printed as the positive error ("root_mean_squared_error").
    Records, fold tables and the scoreboard keep scikit-learn's sign.
    """
    if name.startswith("neg_"):
        return name[len("neg_"):], -value
    return name, value


def summarize_folds(fold_scores: pd.DataFrame, metrics) -> dict:
    """{metric: {"mean", "std"}} over the folds of a fold-score table."""
    return {name: {"mean": float(fold_scores[name].mean()), "std": float(fold_scores[name].std(ddof=1))}
            for name in metrics}


def cross_validate_folds(pipeline, X, y, groups, cv, scorers: dict) -> pd.DataFrame:
    """
    Fits a fresh copy of the whole pipeline on each fold's training part and scores it on the
    validation part. Returns one row per fold with the validation score of every metric.
    """
    scores = cross_validate(pipeline, X, y, groups=groups, cv=cv, scoring=scorers)
    fold_scores = pd.DataFrame({name: scores[f"test_{name}"] for name in scorers})
    fold_scores.insert(0, "fold", range(1, len(fold_scores) + 1))
    return fold_scores


def cross_validate_pipeline(pipeline, X, y, groups, cv, scorers: dict) -> dict:
    """Plain CV of one fixed pipeline. Returns {metric: {"mean", "std"}}."""
    return summarize_folds(cross_validate_folds(pipeline, X, y, groups, cv, scorers), scorers)


def nested_cross_validate(task: str, cfg: dict, X, y, groups, outer_cv, inner_cv, scorers: dict, dates, memory=None):
    """
    Honest estimate of the whole "tune + fit" procedure. For every outer fold: tune on the outer-training
    rows (`tune_pipeline` with `inner_cv`), refit the best pipeline on them (for classification together
    with its decision threshold, tuned on the same inner folds), and score it on the outer-validation
    rows, which took no part in the tuning. Adapted from the course helper, with groups. `outer_cv` and
    `inner_cv` come from the same `cv.strategy`, so a time split stays time-ordered in both loops.

    Returns (fold_scores, oof, folds_id): one row per outer fold (fold sizes, the time blocks for the
    time split, train and validation score of `tuning.metric[task]`, their gap, every validation metric, the
    inner best score, the threshold and the chosen params); the out-of-fold predictions (see
    `out_of_fold_rows`); and the fingerprint of the outer folds (see `folds_fingerprint`).
    """
    metric = cfg["tuning"]["metric"][task]
    rows, oof = [], []
    outer_folds = list(outer_cv.split(X, y, groups))
    for fold, (train_idx, val_idx) in enumerate(outer_folds, start=1):
        X_train, y_train, g_train = X.iloc[train_idx], y.iloc[train_idx], groups.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

        best_params, inner_best = tune_pipeline(task, cfg, X_train, y_train, g_train, inner_cv, memory)
        # classification: the threshold is tuned on the outer-training rows only, like the params
        pipeline, threshold, _ = fit_final(task, build_pipeline(task, cfg, memory).set_params(**best_params),
                                           cfg, X_train, y_train, g_train, inner_cv)

        train_score = scorers[metric](pipeline, X_train, y_train)
        val_scores = {name: scorer(pipeline, X_val, y_val) for name, scorer in scorers.items()}
        oof.append(out_of_fold_rows(task, pipeline, fold, X_val, y_val, groups.iloc[val_idx], dates.iloc[val_idx]))
        rows.append({"fold": fold, **fold_sizes(cfg, dates, train_idx, val_idx),
                     "train": train_score, "validation": val_scores[metric],
                     "gap": train_score - val_scores[metric], **val_scores,
                     "inner_best": inner_best, "threshold": threshold, **best_params})
        shown, val_shown = display_score(metric, val_scores[metric])
        inner_text = "no search" if inner_best is None else f"inner best {display_score(metric, inner_best)[1]:.3f}"
        threshold_text = "" if threshold is None else f", threshold {threshold:.3f}"
        print(f"  outer fold {fold}: {shown} {val_shown:.3f} ({inner_text}), params {best_params}"
              f"{threshold_text}")
    return pd.DataFrame(rows), pd.concat(oof, ignore_index=True), folds_fingerprint(X, outer_folds)


def out_of_fold_rows(task: str, pipeline, fold: int, X_val, y_val, groups_val, dates_val) -> pd.DataFrame:
    """
    One row per validation row of an outer fold, predicted by the model fitted without it: its label in
    train.csv (`row`), customer, purchase date, fold, true value and prediction (probability of returning for
    classification, spend in euros for regression), plus the 0/1 decision with the fold's threshold for
    classification. Saved in the run record, for residual plots and for looking at runs row by row.
    """
    table = pd.DataFrame({"row": X_val.index, "customer_id": groups_val.to_numpy(),
                          "purchase_date": pd.to_datetime(dates_val).dt.strftime("%Y-%m-%d").to_numpy(),
                          "fold": fold, "y_true": y_val.to_numpy()})
    if task == "classification":
        table["y_pred"] = pipeline.predict_proba(X_val)[:, 1]
        table["decision"] = pipeline.predict(X_val)   # the threshold wrapper applies the fold's cut
    else:
        table["y_pred"] = pipeline.predict(X_val)
    return table


def fold_sizes(cfg: dict, dates, train_idx, val_idx) -> dict:
    """
    Training and validation rows of one fold, and the dates that delimit its training and validation
    blocks (shown in the fold table and by `compare`).
    """
    return {"train_rows": len(train_idx), "val_rows": len(val_idx),
            "train_end": dates.iloc[train_idx].max().date(), "val_start": dates.iloc[val_idx].min().date(),
            "val_end": dates.iloc[val_idx].max().date()}


def folds_fingerprint(X, folds) -> str:
    """
    Short hash of the row labels in the validation part of every outer fold, in order. Two runs share it
    only if they were scored on exactly the same rows per fold (same n_splits and cleaned data), which is
    what a fold-by-fold comparison requires. Training rows are left out on purpose: runs that train
    differently (expanding vs sliding window, with or without gap) stay comparable on the same years.
    """
    labels = [list(map(str, X.index[val_idx])) for _, val_idx in folds]
    return hashlib.sha1(json.dumps(labels).encode()).hexdigest()[:10]


def run_path(cfg: dict, timestamp: str) -> Path:
    """results_dir/runs/<timestamp>.json. ":" becomes "-" because Windows does not allow it in file names."""
    return ROOT / cfg["output"]["results_dir"] / "runs" / f"{timestamp.replace(':', '-')}.json"


def load_run(cfg: dict, timestamp: str) -> dict:
    """Loads the run record saved at `timestamp` (as in the file name or the scoreboard's timestamp column)."""
    path = run_path(cfg, timestamp)
    if not path.exists():
        raise FileNotFoundError(f"No run record {path}. The timestamps are listed in "
                                f"{cfg['output']['results_dir']}/runs_<task>.csv and in the runs/ folder.")
    with open(path) as f:
        return json.load(f)


def compare_runs(cfg: dict, timestamp_a: str, timestamp_b: str, metric: str) -> pd.DataFrame:
    """
    Fold-by-fold comparison of `metric` between two saved runs of the same task, given by their timestamps
    (regression metrics keep scikit-learn's sign, so a positive difference still means a is better): one row per
    validation year with both scores and their difference (a - b), then the mean difference and the
    years where a scores higher. No p-value: the yearly folds are few, ordered in time and share most of
    their training rows, so the comparison is read per year (is a better in every period, or only in some?).
    Only runs validated on the same rows per fold can be compared; when they trained differently (window,
    gap), that is printed, since it is often the point of the comparison.
    """
    a, b = load_run(cfg, timestamp_a), load_run(cfg, timestamp_b)
    for run, stamp in ((a, timestamp_a), (b, timestamp_b)):
        if run["cv_strategy"] != "time_series":
            raise ValueError(f"Run {stamp} used cv.strategy {run['cv_strategy']}, which no longer exists: "
                             "retrain it with the time split.")
    if a.get("task") != b.get("task"):
        raise ValueError(f"Run {timestamp_a} is {a.get('task')} and run {timestamp_b} is {b.get('task')}: "
                         "only runs of the same task can be compared.")
    if a["folds_id"] != b["folds_id"]:
        raise ValueError("The runs were validated on different folds (cv.n_splits or the cleaned data changed): "
                         "rerun one of them with the other's settings.")
    folds_a, folds_b = pd.DataFrame(a["folds"]), pd.DataFrame(b["folds"])
    if metric not in folds_a.columns or metric not in folds_b.columns:
        available = [name for name in (a.get("cv_scores") or {}) if name in folds_b.columns]
        raise ValueError(f"Metric {metric} was not scored in both runs. Options: {available}")
    table = folds_a[["fold", "val_start", "val_end"]].copy()
    table["a"], table["b"] = folds_a[metric], folds_b[metric]
    table["difference"] = table["a"] - table["b"]

    print(f"{metric}, fold by fold:  a = {timestamp_a} ({a['model_type']}),  b = {timestamp_b} ({b['model_type']})")
    training = [training_text(run) for run in (a, b)]
    if training[0] != training[1]:
        print(f"Training differs: a = {training[0]}, b = {training[1]}")
    print(table.round(4).to_string(index=False))
    diff = table["difference"]
    print(f"Mean difference (a - b): {diff.mean():+.4f} ± {diff.std(ddof=1):.4f} (std over folds); "
          f"a scores higher in {int((diff > 0).sum())} of {len(diff)} validation years.")
    return table


def training_text(run: dict) -> str:
    """How a run built its training folds: window and gap (records saved before the window option: expanding)."""
    gap = "gap" if run.get("time_gap") else "no gap"
    return f"{describe_window(run.get('window_years'))}, {gap}"


def save_run(task: str, cfg: dict, run: dict) -> Path:
    """
    Saves one run record (strategy, folds fingerprint, fold table, CV scores, out-of-fold predictions) as
    results_dir/runs/<timestamp>.json, and appends its summary to the scoreboard. Named by timestamp
    so the files sort by date and `compare` can find a run by it; task, strategy and model are inside
    the record and in the scoreboard. Records are kept per run, so every run stays comparable.
    """
    path = run_path(cfg, run["trained_at"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(run, f, indent=2, default=str)
    print(f"Saved {path}")
    append_scoreboard(task, cfg, run, path)
    return path


def append_scoreboard(task: str, cfg: dict, run: dict, run_path: Path):
    """Appends one row per run to results_dir/runs_<task>.csv: when, which settings, and mean/std per metric."""
    row = {"timestamp": run["trained_at"], "config_hash": run["config_hash"], "model": run["model_type"],
           "cv_strategy": run["cv_strategy"], "time_gap": "" if run["time_gap"] is None else str(run["time_gap"]),
           "window_years": run.get("window_years") or "", "folds_id": run["folds_id"],
           "threshold": "" if run["threshold"] is None else run["threshold"], "run_file": run_path.name}
    for name, s in run["cv_scores"].items():
        row[f"{name}_mean"], row[f"{name}_std"] = s["mean"], s["std"]
    path = ROOT / cfg["output"]["results_dir"] / f"runs_{task}.csv"
    if path.exists():  # columns can differ between runs (other metrics), so rewrite the whole table
        board = pd.concat([pd.read_csv(path), pd.DataFrame([row])], ignore_index=True)
    else:
        board = pd.DataFrame([row])
    board.to_csv(path, index=False)
    print(f"Appended to {path}")
