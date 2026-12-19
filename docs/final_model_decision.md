# Final model decision

| Task | Final model | Deciding metric (nested CV, mean ± std over the 5 validation years) |
|---|---|---|
| Classification (`repeat_purchase_90d`) | **CatBoost** | F1 0.751 ± 0.030, ROC AUC 0.787 ± 0.036 |
| Regression (`spend_next_90d`) | **Lasso** | RMSE 2,034 ± 283 €, MAE 1,272 ± 93 €, R² 0.424 ± 0.173 |

Every number comes from the model sweep (`python main.py sweep`, 11 models per task, all validated on the same yearly
folds) and is shown in `notebooks/07_model_comparison.ipynb`. Year-by-year comparisons come from
`python main.py compare`.

## How we decided

1. Only runs validated on the same rows (same `folds_id`) are compared.
2. Rank by the deciding metric: **F1** for classification (the Kaggle metric), **RMSE** for regression (the tuning
   metric; MAE and R² are shown next to it). Every model must clearly beat a baseline that needs no training: for
   classification, the F1 of predicting that every customer returns (printed by `train` as "All-positive baseline
   F1", 2p / (1 + p) with p the share that returns, 0.715); for regression, always predicting the mean spend, which
   is what R² = 0 means, so R² must be clearly above 0.
3. Shortlist the models close to the best, then read them year by year: better in (nearly) every year is better; a
   small mean gap won in 3 of 5 years is a tie.
4. Break ties by the most recent year (closest to `test.csv`), stability (std over years), a smaller train-validation
   gap, then simplicity and explainability.

Every swept model beats both baselines, so none was excluded at step 2.

## Classification: CatBoost

| Model | F1 | ROC AUC | Balanced accuracy | F1, most recent year | Train-validation gap (ROC AUC) |
|---|---|---|---|---|---|
| Random forest | 0.755 ± 0.033 | 0.784 ± 0.034 | 0.683 ± 0.026 | 0.792 | 0.082 |
| Hist gradient boosting | 0.754 ± 0.028 | 0.786 ± 0.031 | 0.675 ± 0.023 | 0.795 | 0.089 |
| **CatBoost** | 0.751 ± 0.030 | **0.787 ± 0.036** | **0.690 ± 0.013** | 0.794 | **0.042** |
| LightGBM | 0.750 ± 0.027 | 0.786 ± 0.031 | 0.684 ± 0.027 | 0.792 | 0.077 |
| Logistic regression | 0.747 ± 0.025 | 0.783 ± 0.035 | 0.687 ± 0.017 | 0.783 | 0.006 |

- **F1 is a tie.** Random forest leads CatBoost by 0.004 ± 0.010 on average and wins 3 of the 5 validation years,
  a gap well inside the year-to-year noise. Random forest, hist gradient boosting, CatBoost and LightGBM all lie
  within 0.005 of each other.
- **CatBoost ranks better.** Its ROC AUC is the highest of all models (higher than random forest in 3 of 5 years), so
  its probabilities order customers slightly better, independently of the decision threshold.
- **CatBoost overfits far less.** Its train-validation gap is about half of random forest's, and smaller in every one
  of the 5 years (0.081 / 0.024 / 0.034 / 0.056 / 0.014 against 0.117 / 0.053 / 0.076 / 0.107 / 0.056). A model that
  scores almost the same on the rows it was fitted on as on new years is more likely to hold up on `test.csv`.
- Its balanced accuracy is also the most stable over the years (std 0.013 against 0.026).
- Logistic regression has the smallest gap, but it is not a tie on F1: it falls 0.045 behind in 2023-24.

Final search (`select__min_votes` 1): 295 trees, learning rate 0.016, depth 6, `l2_leaf_reg` 1.24, balanced class
weights. Decision threshold tuned for F1 on the inner folds: 0.400.

## Regression: Lasso

| vs Lasso (RMSE 2,034 €) | RMSE | Mean RMSE difference | Lasso better in | Train-validation gap (RMSE) |
|---|---|---|---|---|
| Ridge | 2,040 | 6 ± 26 € | 3 of 5 years | 243 € |
| XGBoost | 2,053 | 19 ± 114 € | 2 of 5 years (the last 2) | 549 € |
| Gradient boosting | 2,060 | 26 ± 121 € | 3 of 5 years (the last 3) | 584 € |

- **The most recent years favour Lasso.** On the mean the top models are close, but the boosters win the oldest
  validation years and Lasso wins the most recent ones, which are closest to `test.csv`.
- **Lasso overfits far less.** Its train-validation gap is about 214 €, against 550-780 € for the tree boosters.
- **Simplest and most explainable.** Against Ridge it is a tie (6 ± 26 €), and Lasso wins it on simplicity: the L1
  penalty keeps 36 of the 78 columns and sets the rest to 0, so its coefficients are the explanation. The largest are
  `spend_365d`, `purchase_count_180d` (top bin), `prior_total_spend` and `prior_purchase_count`.

Final search: `alpha` 21.8 (`select__min_votes` 1).

Known weakness, shared by every regressor in the sweep: predictions are pulled towards the middle. Lasso predicts
too much for the lowest spenders (about +1,000 € in the bottom decile) and too little for the highest (about
-3,700 € in the top decile). `predict_both` clips predictions at 0 €, since a linear model can predict below it.

### Yeo-Johnson check

Since the chosen regressor is linear, we swept every regressor again with Yeo-Johnson on the skewed columns
(`task_overrides.regression.preprocessing.numeric_transform: "yeo_johnson"`, same folds). It did not help:

| Model | RMSE without | RMSE with Yeo-Johnson | Change |
|---|---|---|---|
| **Lasso** | **2,034** | 2,156 | +122 € |
| Ridge | 2,040 | 2,135 | +95 € |
| Elastic net | 2,047 | 2,141 | +94 € |
| XGBoost | 2,053 | 2,061 | +8 € |
| Gradient boosting | 2,060 | 2,089 | +29 € |
| CatBoost | 2,074 | 2,087 | +13 € |
| LightGBM | 2,092 | 2,058 | -34 € |

- Lasso without the transform is better by 122 ± 127 € and in 4 of 5 years, including the 3 most recent. A likely
  reason: next-90-day spend grows roughly in proportion to past spend in euros, and the transform puts the spend
  columns on a log-like scale, where that relation is no longer a straight line.
- No transformed model beats the Lasso above. The closest, XGBoost, wins 4 of 5 years by 8-98 € but loses 2023 by
  335 €, so its mean is worse (27 ± 176 €); stability (RMSE std 283 against 387 €), the train-validation gap (214
  against 524 €) and simplicity all favour Lasso.

The final regressor keeps `numeric_transform: "none"`.

## Runs

| Task | Model | Sweep run (`results/runs/`) | Final model run |
|---|---|---|---|
| Classification | CatBoost | `2026-12-19T18-41-57` | `2026-12-19T18-56-08` |
| Classification | Random forest (runner-up) | `2026-12-19T18-26-38` | |
| Regression | Lasso | `2026-12-19T18-42-50` | `2026-12-19T18-57-02` |
| Regression | Ridge (runner-up) | `2026-12-19T18-42-24` | |

Training is deterministic (one `seed`): each final model reproduces its sweep run exactly (same scores, params and
threshold). `results/` is not in the repository; `python main.py sweep` recreates the runs, under new timestamps.

The final models are trained with `models.classification.type: "catboost"` and `models.regression.type: "lasso"`:

```bash
python main.py train --task classification
python main.py train --task regression
python main.py predict
```
