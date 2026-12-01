"""
Scorers, cross-validation and nested cross-validation, shared by both tasks; run records, the
scoreboard and the corrected paired t-test that compares runs.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import fbeta_score, get_scorer, make_scorer
from sklearn.model_selection import cross_validate

from src.data import ROOT
from src.models import build_pipeline
from src.tuning import fit_with_threshold, tune_pipeline


def build_scorers(metrics: list) -> dict:
    """{name: scorer} for scikit-learn metric names, plus `fbeta_<beta>` (e.g. fbeta_2)."""
    scorers = {}
    for name in metrics:
        if name.startswith("fbeta_"):
            scorers[name] = make_scorer(fbeta_score, beta=float(name.split("_", 1)[1]), zero_division=0)
        else:
            scorers[name] = get_scorer(name)
    return scorers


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


def nested_cross_validate(task: str, cfg: dict, X, y, groups, outer_cv, inner_cv, scorers: dict, dates):
    """
    Honest estimate of the whole "tune + fit" procedure. For every outer fold: tune on the outer-training
    rows (`tune_pipeline` with `inner_cv`), refit the best pipeline on them (for classification together
    with its decision threshold, tuned on the same inner folds), and score it on the outer-validation
    rows, which took no part in the tuning. Adapted from the course helper, with groups. `outer_cv` and
    `inner_cv` come from the same `cv.strategy`, so a time split stays time-ordered in both loops.

    Returns (fold_scores, oof_pred, folds_id): one row per outer fold (fold sizes, the time blocks for the
    time split, train and validation score of `tuning.metric`, their gap, every validation metric, the
    inner best score, the threshold and the chosen params); the out-of-fold prediction for every row
    (probability of class 1 for classification, NaN for rows no fold validates); and the fingerprint of
    the outer folds (see `folds_fingerprint`).
    """
    metric = cfg["tuning"]["metric"]
    rows = []
    oof_pred = np.full(len(X), np.nan)
    outer_folds = list(outer_cv.split(X, y, groups))
    for fold, (train_idx, val_idx) in enumerate(outer_folds, start=1):
        X_train, y_train, g_train = X.iloc[train_idx], y.iloc[train_idx], groups.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

        best_params, inner_best = tune_pipeline(task, cfg, X_train, y_train, g_train, inner_cv)
        pipeline = build_pipeline(task, cfg).set_params(**best_params)
        threshold = None
        if task == "classification":  # the threshold is tuned on the outer-training rows only, like the params
            pipeline, threshold = fit_with_threshold(pipeline, cfg, X_train, y_train, g_train, inner_cv)
        else:
            pipeline.fit(X_train, y_train)

        train_score = scorers[metric](pipeline, X_train, y_train)
        val_scores = {name: scorer(pipeline, X_val, y_val) for name, scorer in scorers.items()}
        oof_pred[val_idx] = (pipeline.predict_proba(X_val)[:, 1] if task == "classification"
                             else pipeline.predict(X_val))
        rows.append({"fold": fold, **fold_sizes(cfg, dates, train_idx, val_idx),
                     "train": train_score, "validation": val_scores[metric],
                     "gap": train_score - val_scores[metric], **val_scores,
                     "inner_best": inner_best, "threshold": threshold, **best_params})
        inner_text = "no search" if inner_best is None else f"inner best {inner_best:.3f}"
        threshold_text = "" if threshold is None else f", threshold {threshold:.3f}"
        print(f"  outer fold {fold}: {metric} {val_scores[metric]:.3f} ({inner_text}), params {best_params}"
              f"{threshold_text}")
    return pd.DataFrame(rows), oof_pred, folds_fingerprint(X, outer_folds)


def fold_sizes(cfg: dict, dates, train_idx, val_idx) -> dict:
    """
    Training and validation rows of one fold (their ratio is what the corrected paired test needs) and,
    for the time split, the dates that delimit the training and validation blocks.
    """
    sizes = {"train_rows": len(train_idx), "val_rows": len(val_idx)}
    if cfg["cv"]["strategy"] == "time_series":
        sizes.update(train_end=dates.iloc[train_idx].max().date(), val_start=dates.iloc[val_idx].min().date(),
                     val_end=dates.iloc[val_idx].max().date())
    return sizes


def folds_fingerprint(X, folds) -> str:
    """
    Short hash of the row labels in the training and validation part of every outer fold, in order. Two
    runs share it only if they used exactly the same folds (same strategy, n_splits, seed, gap and cleaned
    data), which is what a paired comparison of their fold scores requires.
    """
    labels = [[list(map(str, X.index[idx])) for idx in fold] for fold in folds]
    return hashlib.sha1(json.dumps(labels).encode()).hexdigest()[:10]


def corrected_paired_test(scores_a, scores_b, test_train_ratio: float) -> dict:
    """
    Corrected paired t-test (Nadeau & Bengio, 2003) for two models scored on the same CV folds.
    Folds share most of their training rows, so their scores are correlated and the plain
    t-test is overconfident; the variance of the differences is inflated by `test_train_ratio`
    (validation rows / training rows per fold: about 1 / (k - 1) for k-fold).

    Returns the mean difference (a - b), the folds where a scores higher, t and the two-sided
    p-value. From the course helpers.
    """
    diff = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    k = len(diff)
    se = np.sqrt((1 / k + test_train_ratio) * diff.var(ddof=1))
    t = float(diff.mean() / se) if se > 0 else 0.0
    p_value = float(2 * stats.t.sf(abs(t), df=k - 1))
    return {"mean_diff": float(diff.mean()), "wins": f"{int((diff > 0).sum())}/{k}", "t": t, "p_value": p_value}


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


def compare_runs(cfg: dict, timestamp_a: str, timestamp_b: str, metric: str) -> dict:
    """
    Corrected paired t-test on `metric` between two saved run records, given by their timestamps.
    Only stratified_group runs on the same outer folds can be compared: the test assumes folds that are
    random resamples of the data, which expanding time-series folds are not.
    """
    a, b = load_run(cfg, timestamp_a), load_run(cfg, timestamp_b)
    if a["cv_strategy"] != "stratified_group" or b["cv_strategy"] != "stratified_group":
        raise ValueError(f"Cannot compare a {a['cv_strategy']} run with a {b['cv_strategy']} run: the corrected "
                         "paired t-test only applies to stratified_group runs (time-series folds are not random "
                         "resamples).")
    if a["folds_id"] != b["folds_id"]:
        raise ValueError("The runs used different outer folds (n_splits, seed or the cleaned data changed): "
                         "rerun one of them with the other's settings.")
    folds_a, folds_b = pd.DataFrame(a["folds"]), pd.DataFrame(b["folds"])
    test_train_ratio = float((folds_a["val_rows"] / folds_a["train_rows"]).mean())
    return corrected_paired_test(folds_a[metric], folds_b[metric], test_train_ratio)


def save_run(task: str, cfg: dict, run: dict) -> Path:
    """
    Saves one run record (strategy, folds fingerprint, fold table, CV scores) as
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
           "cv_strategy": run["cv_strategy"], "time_gap": "" if run["time_gap"] is None else str(run["time_gap"]), "folds_id": run["folds_id"],
           "threshold": run["threshold"], "run_file": run_path.name}
    for name, s in run["cv_scores"].items():
        row[f"{name}_mean"], row[f"{name}_std"] = s["mean"], s["std"]
    path = ROOT / cfg["output"]["results_dir"] / f"runs_{task}.csv"
    if path.exists():  # columns can differ between runs (other metrics), so rewrite the whole table
        board = pd.concat([pd.read_csv(path), pd.DataFrame([row])], ignore_index=True)
    else:
        board = pd.DataFrame([row])
    board.to_csv(path, index=False)
    print(f"Appended to {path}")
