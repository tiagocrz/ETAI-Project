"""Batch prediction. predict_both() is the only place where the two models are combined."""
import json

import joblib
import numpy as np
import pandas as pd

from src.cleaning import clean
from src.data import ROOT, join_clientes, load_raw, split_xyg
from src.splitting import describe_window


def predict_both(classifier, regressor, X_clf: pd.DataFrame, X_reg: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """
    P(return) and the 0/1 decision (P >= threshold) for every row, and the expected spend for the rows with
    decision 1 (NaN for the others, and for all rows when `regressor` is None). Each model gets the X built
    from its own config (`X_clf`, `X_reg`: same rows). Spend is clipped at 0: a linear model on euros can
    predict below it.
    """
    proba = classifier.predict_proba(X_clf)[:, 1]
    decision = (proba >= threshold).astype(int)
    spend = np.full(len(X_clf), np.nan)
    returns = decision == 1
    if regressor is not None and returns.any():
        spend[returns] = np.clip(regressor.predict(X_reg[returns]), 0, None)
    return pd.DataFrame({"proba": proba, "decision": decision, "spend": spend}, index=X_clf.index)


def load_model(task: str, cfg: dict):
    """Loads models_dir/<task>.joblib and its metadata. Never retrains."""
    models_dir = ROOT / cfg["output"]["models_dir"]
    with open(models_dir / f"{task}_meta.json") as f:
        meta = json.load(f)
    return joblib.load(models_dir / f"{task}.joblib"), meta


def describe_model(meta: dict) -> str:
    """One line on a loaded model: type, when it was trained and how it was validated."""
    gap_text = ", with gap" if meta["time_gap"] else ", no gap"
    threshold = meta["threshold"]                 # None for regression
    return (f"{meta['task']} {meta['model_type']} trained {meta['trained_at']} "
            f"(cv.strategy {meta['cv_strategy']}{gap_text}, {describe_window(meta['window_years'])}"
            + ("" if threshold is None else f", threshold {threshold:.3f}") + ")")


def run_predict(cfg: dict):
    """
    Predicts every test row and writes the Kaggle CSV (ID, repeat_purchase_90d) in the same row order as
    sample_submission.csv and, when a regression model is saved, the regression CSV (ID, repeat_purchase_90d,
    spend_next_90d) for the rows predicted to return. Each model reads X with the config it was trained with
    (saved in its meta). Each row uses only itself, the models and clientes.csv.
    """
    classifier, clf_meta = load_model("classification", cfg)
    print(f"Loaded {describe_model(clf_meta)}")
    regressor, reg_meta = None, None
    if (ROOT / cfg["output"]["models_dir"] / "regression.joblib").exists():
        regressor, reg_meta = load_model("regression", cfg)
        print(f"Loaded {describe_model(reg_meta)}")
    else:
        print("No regression model saved: run `python main.py train --task regression` for the regression CSV.")

    # cleaned and joined with the classifier's saved config, so test is prepared exactly as its training data was
    # (task_overrides can't change cleaning or the join, so both models share these settings)
    test = join_clientes(clean(load_raw(cfg, "test_file"), clf_meta["config"]), clf_meta["config"])
    X_clf, _, _ = split_xyg(test, clf_meta["config"], "classification")
    X_reg = split_xyg(test, reg_meta["config"], "regression")[0] if reg_meta else None
    preds = predict_both(classifier, regressor, X_clf, X_reg, clf_meta["threshold"])

    id_col, target = cfg["data"]["id_column"], cfg["data"]["targets"]["classification"]
    preds.index = test[id_col].values
    submission = load_raw(cfg, "sample_submission_file")[[id_col]]
    submission[target] = submission[id_col].map(preds["decision"])
    if submission[target].isna().any() or len(submission) != len(test):
        raise ValueError("Test IDs do not match sample_submission.csv")
    submission[target] = submission[target].astype(int)

    results_dir = ROOT / cfg["output"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / "submission_classification.csv"
    submission.to_csv(path, index=False)
    print(f"Wrote {path} ({len(submission)} rows, {submission[target].mean():.1%} predicted to return)")

    if regressor is not None:
        spend_target = cfg["data"]["targets"]["regression"]
        returning = submission[submission[target] == 1].copy()
        returning[spend_target] = returning[id_col].map(preds["spend"])
        path = results_dir / "submission_regression.csv"
        returning.to_csv(path, index=False)
        print(f"Wrote {path} ({len(returning)} rows predicted to return, "
              f"median expected spend {returning[spend_target].median():.0f})")
