"""
Explanations of the saved models (SHAP, LIME) and the analyses built on them: global importance, calibration of
P(return) and a range for the spend (split-conformal). Used by `python main.py explain`, the client and the
notebooks. Nothing here refits a model.
"""
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

from src.data import ROOT
from src.evaluate import load_run, run_path
from src.features import _FEATURES
from src.predict import load_model
from src.splitting import window_rows
from src.train import load_training_data, write_json
from src.tuning import unwrap_pipeline


# -------------------------- SHAP --------------------------

def model_input(pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """
    The columns the final model receives: X passed through every step but the model, with the transformer
    prefixes ("numeric__", "categorical__", "bins__") taken off the names.
    """
    names = [name.split("__", 1)[-1] for name in pipeline[:-1].get_feature_names_out()]
    values = pipeline[:-1].transform(X)
    if hasattr(values, "toarray"):          # some encoders return a sparse matrix
        values = values.toarray()
    return pd.DataFrame(values, columns=names, index=X.index)


def is_classifier(pipeline) -> bool:
    return hasattr(pipeline[-1], "predict_proba")


def model_output(pipeline, X: pd.DataFrame) -> np.ndarray:
    """What SHAP explains: the probability of returning for a classifier, the predicted euros for a regressor."""
    return pipeline.predict_proba(X)[:, 1] if is_classifier(pipeline) else pipeline.predict(X)


def make_explainer(pipeline, X_background: pd.DataFrame, n_background: int, seed: int):
    """
    A SHAP explainer of the pipeline's model, compared with `n_background` rows of X_background. A linear
    regressor (Lasso) gets LinearExplainer, exact: coefficient x (value - background mean). A tree model gets
    TreeExplainer, exact and fast, in probability of returning for a classifier. Any other model falls back to
    SHAP's model-agnostic explainer, which is much slower.
    """
    model = pipeline[-1]
    sample = X_background.sample(min(n_background, len(X_background)), random_state=seed)
    background = model_input(pipeline, sample)
    if hasattr(model, "coef_") and not is_classifier(pipeline):
        return shap.LinearExplainer(model, background)
    try:
        return shap.TreeExplainer(model, data=background,
                                  model_output="probability" if is_classifier(pipeline) else "raw")
    except Exception:                       # not a tree model
        predict = (lambda data: model.predict_proba(data)[:, 1]) if is_classifier(pipeline) else model.predict
        return shap.Explainer(predict, background)


def original_column(name: str, categoricals: list) -> str:
    """The X column a model column comes from: one-hot categories and bins belong to their source column."""
    if "_bin_" in name:
        return name.split("_bin_")[0]
    return next((col for col in categoricals if name.startswith(col + "_")), name)


def display_values(X: pd.DataFrame) -> pd.DataFrame:
    """X plus every engineered feature computed from it: the values shown next to each SHAP value."""
    out = X.copy()
    for name, (function, inputs) in _FEATURES.items():
        if name not in out.columns and all(col in out.columns for col in inputs):
            out[name] = function(out)
    return out


def shap_values(task: dict, X_rows: pd.DataFrame) -> shap.Explanation:
    """
    SHAP values of X_rows for one loaded task (see `load_task`), one value per original column: the values of
    a categorical's one-hot columns and of a feature's bins are summed into that column. SHAP values add up,
    so each row's total is unchanged. `data` holds the row's own values (e.g. "Payment 7", 23 purchases).
    """
    explanation = task["explainer"](model_input(task["pipeline"], X_rows))
    raw_values, base_values = explanation.values, np.asarray(explanation.base_values)
    if raw_values.ndim == 3:                # one set per class (random forest): keep "returns" (class 1)
        raw_values, base_values = raw_values[..., 1], base_values[..., 1]
    names = list(explanation.feature_names)
    columns = [original_column(name, task["categoricals"]) for name in names]
    values = pd.DataFrame(raw_values, columns=names).T.groupby(columns, sort=False).sum().T
    shown = display_values(X_rows).reindex(columns=values.columns)   # flags like is_first_purchase: no raw value
    return shap.Explanation(values=values.to_numpy(), base_values=np.broadcast_to(base_values, len(X_rows)),
                            data=shown.to_numpy(dtype=object), feature_names=list(values.columns))


def check_additivity(explanation: shap.Explanation, predictions: np.ndarray):
    """
    Self-check: for every row, base value + its SHAP values = the model's prediction. The tolerance is 0.02
    because SHAP's tree algorithm with a background sample leaves a small gap on a few rows (3 of 1,000 on the
    random forest, at most 0.01); a mistake in grouping the columns would be far larger.
    """
    totals = explanation.base_values + explanation.values.sum(axis=1)
    if not np.allclose(totals, predictions, atol=0.02):
        raise AssertionError(f"SHAP values don't add up to the predictions (largest gap "
                             f"{np.abs(totals - predictions).max():.4f})")


def plain(value):
    """A value as JSON can hold it: numbers as float, text as text, missing as None."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    return value if isinstance(value, str) else float(value)


def top_factors(one_row: shap.Explanation, k: int) -> list:
    """
    The k columns that move one prediction most, as [column, its value, SHAP value], then the rest summed as
    ["everything else", None, total], so base value + all listed SHAP values = the prediction.
    """
    order = np.argsort(-np.abs(one_row.values))
    factors = [[one_row.feature_names[i], plain(one_row.data[i]), float(one_row.values[i])] for i in order[:k]]
    return factors + [["everything else", None, float(one_row.values[order[k:]].sum())]]


def global_importance(explanation: shap.Explanation) -> list:
    """
    Per column, most important first: mean |SHAP| (how much it moves a prediction on average, in either
    direction) and its direction, the correlation between its value and its SHAP value (> 0: higher values
    raise the prediction). Text categories and constant columns have no direction (None).
    """
    rows = []
    for j, name in enumerate(explanation.feature_names):
        values = pd.to_numeric(pd.Series(explanation.data[:, j]), errors="coerce")
        known = values.notna().to_numpy()
        varies = values[known].nunique() > 1 and np.ptp(explanation.values[known, j]) > 0   # e.g. a 0 Lasso weight
        direction = np.corrcoef(values[known], explanation.values[known, j])[0, 1] if varies else np.nan
        rows.append({"feature": name, "mean_abs_shap": float(np.abs(explanation.values[:, j]).mean()),
                     "direction": plain(direction)})
    return sorted(rows, key=lambda row: -row["mean_abs_shap"])


# -------------------------- LIME --------------------------

def lime_explanation(pipeline, X_background, row, categoricals, num_features=8, num_samples=5000, seed=42):
    """
    One LIME explanation of `row` (a one-row DataFrame) in the original columns. Gaps are filled (median /
    most frequent) and categories coded as integers, because LIME can only sample numbers; they are decoded
    before calling the pipeline. Dates (the purchase date, read by the calendar features) are not sampled: they
    keep the row's value. Works for classifiers (probability of the positive class) and regressors.
    """
    dates = [c for c in X_background.columns if pd.api.types.is_datetime64_any_dtype(X_background[c])]
    columns = [c for c in X_background.columns if c not in dates]
    cat_cols = [c for c in categoricals if c in columns]
    fill = {c: X_background[c].mode()[0] if c in cat_cols else X_background[c].median() for c in columns}
    categories = {c: list(pd.unique(X_background[c].fillna(fill[c]))) for c in cat_cols}
    codes = {c: {value: i for i, value in enumerate(categories[c])} for c in cat_cols}

    def encode(df):        # into numbers LIME can sample
        out = df[columns].fillna(fill)
        for c in cat_cols:
            out[c] = out[c].map(codes[c]).fillna(0)
        return out.astype(float).values

    def predict(values):   # decodes the categories and asks the whole pipeline
        df = pd.DataFrame(values, columns=columns)
        for c in cat_cols:
            df[c] = [categories[c][int(round(v))] for v in df[c]]
        for c in dates:
            df[c] = row[c].iloc[0]
        return pipeline.predict_proba(df) if is_classifier(pipeline) else pipeline.predict(df)

    explainer = LimeTabularExplainer(
        encode(X_background), feature_names=columns, mode="classification" if is_classifier(pipeline) else "regression",
        categorical_features=[columns.index(c) for c in cat_cols],
        categorical_names={columns.index(c): [str(v) for v in categories[c]] for c in cat_cols},
        class_names=["no", "yes"] if is_classifier(pipeline) else None, random_state=seed)
    return explainer.explain_instance(encode(row)[0], predict, num_features=num_features, num_samples=num_samples)


# -------------------------- Loading a saved model to explain --------------------------

def load_task(cfg: dict, task: str) -> dict:
    """
    One saved model, ready to explain: the model, its meta and fitted pipeline, the config it was trained with,
    its training rows from the window the final model learned from (`cv.window_years`), and a SHAP explainer
    whose background is a sample of those rows. Loads only; never refits.
    """
    model, meta = load_model(task, cfg)
    task_cfg = meta["config"]
    X, y, _, dates = load_training_data(task_cfg, task)
    recent = window_rows(task_cfg, dates)
    pipeline = unwrap_pipeline(model)
    return {"name": task, "model": model, "meta": meta, "cfg": task_cfg, "pipeline": pipeline,
            "X": X[recent], "y": y[recent],
            "categoricals": task_cfg["features"]["categorical"] + task_cfg["data"]["clientes_columns"],
            "explainer": make_explainer(pipeline, X[recent], cfg["explain"]["n_background"], cfg["seed"])}


def out_of_fold(cfg: dict, meta: dict) -> pd.DataFrame:
    """
    The out-of-fold predictions of a saved model's nested CV, from its run record: each row predicted by a
    model that never saw its validation year. Regression predictions are clipped at 0, as `predict_both` does.
    """
    path = run_path(cfg, meta["trained_at"])
    if not path.exists():
        raise FileNotFoundError(f"No run record for the {meta['task']} model trained {meta['trained_at']} ({path}). "
                                f"Retrain it: python main.py train --task {meta['task']}")
    oof = pd.DataFrame(load_run(cfg, meta["trained_at"])["oof"])
    if meta["task"] == "regression":
        oof["y_pred"] = oof["y_pred"].clip(lower=0)
    return oof


def fold_label(fold_rows: pd.DataFrame) -> str:
    """The validation year of a fold as its first and last purchase month, e.g. "2023-07 to 2024-06"."""
    dates = pd.to_datetime(fold_rows["purchase_date"])
    return f"{dates.min():%Y-%m} to {dates.max():%Y-%m}"


# -------------------------- Calibration --------------------------

def calibration(oof: pd.DataFrame, n_bins: int) -> dict:
    """
    How far P(return) can be read as a probability, on out-of-fold predictions. Reliability table: per
    probability bin, the mean predicted probability against the share that actually returned. Brier score
    (mean squared gap between probability and outcome; lower is better) overall and per validation year, next
    to the Brier score of always predicting that year's return rate (the score of a model that knows nothing).
    """
    returned, predicted = calibration_curve(oof["y_true"], oof["y_pred"], n_bins=n_bins)
    rows_per_bin = np.histogram(oof["y_pred"], bins=np.linspace(0, 1, n_bins + 1))[0]
    years = [{"year": fold_label(rows), "brier": brier_score_loss(rows["y_true"], rows["y_pred"]),
              "brier_base_rate": brier_score_loss(rows["y_true"], np.full(len(rows), rows["y_true"].mean()))}
             for _, rows in oof.groupby("fold")]
    return {"bins": [{"predicted": float(p), "returned": float(r)} for p, r in zip(predicted, returned)],
            "rows_per_bin": rows_per_bin[rows_per_bin > 0].tolist(),
            "brier": brier_score_loss(oof["y_true"], oof["y_pred"]), "by_year": years}


# -------------------------- Spend range (split-conformal) --------------------------

def conformal_halfwidth(errors, coverage: float) -> float:
    """
    The margin m such that prediction ± m holds the true spend for a `coverage` share of new purchases, if their
    errors look like these: the ceil((n + 1) * coverage)-th smallest absolute error (Lei et al., 2018).
    """
    errors = np.sort(np.abs(np.asarray(errors, dtype=float)))
    k = int(np.ceil((len(errors) + 1) * coverage))
    return float(errors[min(k, len(errors)) - 1])      # k > n would need an endless margin: take the largest error


def spend_range(spend, halfwidth: float):
    """prediction ± halfwidth, cut at 0 because spend can't be negative."""
    return np.clip(spend - halfwidth, 0, None), spend + halfwidth


def honest_ranges(oof: pd.DataFrame, coverage: float) -> pd.DataFrame:
    """
    Time-honest spend ranges: each validation year after the first gets the margin from the errors of the earlier
    years only. One row per out-of-fold purchase, with its margin, range and whether the true spend fell inside.
    """
    years = []
    for fold in sorted(oof["fold"].unique())[1:]:
        past, year = oof[oof["fold"] < fold], oof[oof["fold"] == fold].copy()
        year["halfwidth"] = conformal_halfwidth(past["y_true"] - past["y_pred"], coverage)
        year["low"], year["high"] = spend_range(year["y_pred"], year["halfwidth"])
        year["inside"] = year["y_true"].between(year["low"], year["high"])
        years.append(year)
    return pd.concat(years)


def coverage_by_year(oof: pd.DataFrame, coverage: float) -> list:
    """Share of each validation year's true spends inside its time-honest range (should be close to `coverage`)."""
    return [{"year": fold_label(year), "halfwidth": float(year["halfwidth"].iloc[0]),
             "coverage": float(year["inside"].mean()), "rows": len(year)}
            for _, year in honest_ranges(oof, coverage).groupby("fold")]


def coverage_by_size(oof: pd.DataFrame, coverage: float, n_groups: int = 4) -> list:
    """
    The same check by size of the forecast (quartiles of predicted spend): one margin for everyone is too wide for
    small forecasts and too narrow for large ones. `above` is the share that spent more than the range.
    """
    ranges = honest_ranges(oof, coverage)
    ranges["group"] = pd.qcut(ranges["y_pred"], n_groups, labels=False)
    return [{"forecast_from": float(rows["y_pred"].min()), "forecast_to": float(rows["y_pred"].max()),
             "coverage": float(rows["inside"].mean()), "above": float((rows["y_true"] > rows["high"]).mean()),
             "rows": len(rows)} for _, rows in ranges.groupby("group")]


def size_coverage(spend: float, by_size: list) -> float:
    """
    How often the range held the real spend, in the check above, for forecasts the size of `spend`: the coverage of
    the first size group whose largest forecast reaches it (the largest group for anything bigger). Shown next to
    each range, because the 80% only holds on average: about half the time for the largest forecasts.
    """
    return next((group["coverage"] for group in by_size if spend <= group["forecast_to"]), by_size[-1]["coverage"])


def spend_interval(cfg: dict, regression_meta: dict) -> dict:
    """The margin of the spend range from all out-of-fold errors of the saved regressor, with its checks."""
    oof = out_of_fold(cfg, regression_meta)
    coverage = cfg["explain"]["interval_coverage"]
    return {"coverage": coverage, "halfwidth": conformal_halfwidth(oof["y_true"] - oof["y_pred"], coverage),
            "by_year": coverage_by_year(oof, coverage), "by_size": coverage_by_size(oof, coverage)}


def high_spend_cut(regression: dict, quantile: float) -> float:
    """Spend from which a returning customer counts as high value: a quantile of the regressor's predictions on
    the customers it trained on."""
    return float(np.quantile(np.clip(regression["pipeline"].predict(regression["X"]), 0, None), quantile))


# -------------------------- python main.py explain --------------------------

def run_explain(cfg: dict):
    """
    Explains both saved models and writes results_dir/explain.json for the interface: for each model, the base
    value and the global importance (SHAP on `explain.n_rows` rows of its training window, checked to add up to
    the predictions); the calibration of P(return); the spend range's margin and its yearly coverage; and the
    cuts the client's segments use.
    """
    settings = cfg["explain"]
    summary = {"models": {}}
    tasks = {}
    for name in ("classification", "regression"):
        task = tasks[name] = load_task(cfg, name)
        rows = task["X"].sample(min(settings["n_rows"], len(task["X"])), random_state=cfg["seed"])
        explanation = shap_values(task, rows)
        check_additivity(explanation, model_output(task["pipeline"], rows))
        summary["models"][name] = {"model_type": task["meta"]["model_type"], "trained_at": task["meta"]["trained_at"],
                                   "rows_explained": len(rows), "base_value": float(explanation.base_values.mean()),
                                   "importance": global_importance(explanation)}
        print(f"{name}: SHAP on {len(rows)} training rows, top 5: "
              + ", ".join(row["feature"] for row in summary["models"][name]["importance"][:5]))

    clf_meta = tasks["classification"]["meta"]
    summary["threshold"] = clf_meta["threshold"]
    summary["calibration"] = calibration(out_of_fold(cfg, clf_meta), settings["calibration_bins"])
    summary["spend_interval"] = spend_interval(cfg, tasks["regression"]["meta"])
    summary["high_spend_cut"] = high_spend_cut(tasks["regression"], cfg["client"]["high_spend_quantile"])
    print(f"Brier score {summary['calibration']['brier']:.3f} (out-of-fold); spend range ± "
          f"€{summary['spend_interval']['halfwidth']:,.0f} for {settings['interval_coverage']:.0%} coverage, by year: "
          + ", ".join(f"{row['coverage']:.0%}" for row in summary["spend_interval"]["by_year"]))
    write_json(summary, ROOT / cfg["output"]["results_dir"] / "explain.json")
