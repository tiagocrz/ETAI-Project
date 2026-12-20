# Final model decision

| Task | Final model | Deciding metric (nested CV, mean ± std over the 5 validation years) |
|---|---|---|
| Classification (`repeat_purchase_90d`) | **Random forest** | F1 0.754 ± 0.030, ROC AUC 0.786 ± 0.035 |
| Regression (`spend_next_90d`) | **Lasso** | RMSE 2,007 ± 278 €, MAE 1,251 ± 58 €, R² 0.442 ± 0.155 |

Every number comes from the model sweep (`python main.py sweep`, 11 models per task, all validated on the same yearly
folds) and is shown in `notebooks/07_model_comparison.ipynb`. Year-by-year comparisons come from
`python main.py compare`. The sweep ran with the strict train-validation gap (`src/splitting.py`: a training row must
be more than 90 days older than the first validation date, so its 90-day label window never reaches into the
validation year) and without `random_noise`.

## How we decided

1. Only runs validated on the same rows (same `folds_id`) are compared.
2. Rank by the deciding metric: **F1** for classification (the Kaggle metric), **RMSE** for regression (the tuning
   metric; MAE and R² are shown next to it). Every model must clearly beat a baseline that needs no training: for
   classification, the F1 of predicting that every customer returns (printed by `train` as "All-positive baseline
   F1", 2p / (1 + p) with p the share that returns, 0.715); for regression, always predicting the mean spend, which
   is what R² = 0 means, so R² must be clearly above 0.
3. Shortlist the models close to the best, then read them year by year: better in (nearly) every year is better; a
   small mean gap won in 3 of 5 years is a tie.
4. Break ties by the most recent year (closest to `test.csv`) when its difference is larger than the year-to-year
   noise (the std of the yearly differences), then stability (std over years), a smaller train-validation gap, then
   simplicity and explainability.

Every swept model beats both baselines, so none was excluded at step 2.

## Classification: random forest

| Model | F1 | ROC AUC | Balanced accuracy | F1, most recent year | Train-validation gap (ROC AUC) |
|---|---|---|---|---|---|
| **Random forest** | **0.754 ± 0.030** | 0.786 ± 0.035 | 0.676 ± 0.020 | 0.790 | 0.085 |
| Hist gradient boosting | 0.754 ± 0.035 | 0.787 ± 0.036 | 0.679 ± 0.023 | 0.797 | 0.104 |
| CatBoost | 0.749 ± 0.026 | 0.787 ± 0.035 | 0.698 ± 0.013 | 0.786 | 0.061 |
| Logistic regression | 0.747 ± 0.027 | 0.783 ± 0.036 | 0.698 ± 0.016 | 0.786 | 0.003 |
| SVM | 0.747 ± 0.029 | 0.783 ± 0.033 | 0.696 ± 0.017 | 0.790 | 0.006 |

F1 of random forest against each runner-up, year by year (2020-21 to 2024-25):

| Random forest vs | Mean F1 difference | Per year | Random forest better in |
|---|---|---|---|
| Hist gradient boosting | +0.000 ± 0.006 | +0.008 / -0.002 / +0.003 / -0.001 / -0.007 | 2 of 5 years: a tie |
| CatBoost | +0.005 ± 0.007 | +0.004 / +0.006 / -0.005 / +0.014 / +0.005 | 4 of 5 years |
| Logistic regression | +0.007 ± 0.009 | -0.004 / +0.008 / +0.004 / +0.021 / +0.004 | 4 of 5 years |
| SVM | +0.007 ± 0.015 | +0.004 / -0.001 / -0.002 / +0.034 / 0.000 | equal in 3 years, better in 2 |

- **Random forest has the highest F1** (the Kaggle metric) and is better than CatBoost and logistic regression in 4
  of the 5 validation years.
- **SVM is never clearly better.** It is level with random forest in 3 years (within 0.002) and falls 0.034 behind
  in 2023-24. Its train-validation gap is much smaller (0.006), but its RBF kernel and calibration step make it the
  hardest model to explain.
- **Hist gradient boosting is a tie.** It wins the most recent year by 0.007, a single-year difference about the size
  of the year-to-year noise (std of the differences 0.006). The other tie-breakers favour random forest: steadier F1
  (std 0.030 against 0.035), a smaller train-validation gap in every year (0.118 / 0.070 / 0.087 / 0.089 / 0.061
  against 0.131 / 0.086 / 0.101 / 0.120 / 0.083), and a simpler model (independent trees, no learning rate).
- CatBoost and logistic regression have a higher and steadier balanced accuracy (0.698 against 0.676), and ROC AUC is
  a tie among the top five (0.783-0.787), so neither changes the ranking.

What the F1 means:

- **The margin over the baseline is modest.** F1 0.754 against 0.715 for predicting that every customer returns
  (+0.039). With 56% of purchases followed by a return, that baseline already scores well on F1. ROC AUC (0.786), which
  does not depend on the threshold, shows the model ranks customers clearly better than chance.
- **F1 only rewards the "returns" class.** Correctly spotting a customer who will not return earns no F1 (true
  negatives are not in the formula), so a threshold tuned for F1 leans towards predicting returns (the cut is 0.444).
  The Kaggle metric is F1, so the submission keeps that cut. For the business use of finding customers who will not
  come back, balanced accuracy (0.676, in the table) is the fairer summary, and a higher cut would flag more of them;
  the probability itself, which the client shows, does not depend on the cut.

Final search (`select__min_votes` 1): 359 trees, `max_depth` 11, `min_samples_leaf` 4, `min_samples_split` 37,
`max_features` "log2", balanced class weights. Decision threshold tuned for F1 on the inner folds: 0.444.

Tuning helped: the same random forest without the search (library defaults, `min_votes` 2, only the threshold tuned)
scores F1 0.733 on the same 5 validation years and 6-year window (`notebooks/02_splitting-and-evaluation.ipynb`,
section 2), against 0.754 tuned.

## Regression: Lasso

| vs Lasso (RMSE 2,007 €) | RMSE | Mean RMSE difference | Lasso better in | Train-validation gap (RMSE) |
|---|---|---|---|---|
| Elastic net | 2,031 | 24 ± 67 € | 3 of 5 years | 241 € |
| Gradient boosting | 2,035 | 28 ± 90 € | 4 of 5 years (the last 4) | 494 € |
| Ridge | 2,036 | 29 ± 38 € | 4 of 5 years | 258 € |
| XGBoost | 2,050 | 43 ± 118 € | 3 of 5 years | 560 € |

- **Lowest RMSE and highest R²** (0.442) of all regressors, and better than ridge and gradient boosting in 4 of 5
  years.
- **Elastic net is a tie** (3 of 5 years). It wins the most recent year by 21 €, but Lasso is steadier (RMSE std 278
  against 301 €), has a smaller gap (211 against 241 €) and one hyperparameter instead of two.
- **Lasso overfits least.** Its train-validation gap is 211 €, against 241-258 € for the other linear models and
  494-787 € for the tree models.
- **Simplest and most explainable.** The L1 penalty keeps 36 of the 78 columns and sets the rest to 0, so its
  coefficients are the explanation. The largest are `spend_365d`, `purchase_count_180d` (top bin),
  `prior_total_spend` and `prior_purchase_count`.

Final search: `alpha` 21.8 (`select__min_votes` 1).

Known weakness, shared by every regressor in the sweep: predictions are pulled towards the middle. Lasso predicts
too much for the lowest spenders (about +950 € in the bottom decile) and too little for the highest (about -3,600 €
in the top decile). `predict_both` clips predictions at 0 €, since a linear model can predict below it.

### Yeo-Johnson check

Since the chosen regressor is linear, we swept every regressor again with Yeo-Johnson on the skewed columns
(`task_overrides.regression.preprocessing.numeric_transform: "yeo_johnson"`, same folds). These runs predate the
strict gap and still had `random_noise`, so compare the two columns with each other, not with the tables above.
It did not help:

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

### `cost_is_zero` check

A 0 cost (7.5% of rows) is a different kind of invoice (EDA 11.3), but Lasso puts `Custo` on one straight line, so we
swept every regressor again with the 0/1 flag `cost_is_zero` added (`task_overrides.regression.features.engineered`,
same folds). It made Lasso worse:

| Lasso | RMSE | MAE | R² | RMSE 2020-21 |
|---|---|---|---|---|
| **Without the flag** | **2,007 ± 278 €** | **1,251 €** | **0.442** | **2,098 €** |
| With the flag | 2,030 ± 288 € | 1,276 € | 0.431 | 2,205 € |

- Four of the five years are unchanged (within 7 €). In 2020-21 the outer fold's search picked other settings
  (`min_votes` 1, `alpha` 222) and lost 107 €.
- The flag never reaches the final Lasso: with it, the final search picks `min_votes` 2, and the selector keeps 20
  columns without `cost_is_zero`. It changes which settings win the search, not the model's coefficients.
- Lasso still ranked first among ties (elastic net 2,027 €, better in 2 of 5 years), so the model choice did not
  depend on it.

The final regressor does not use `cost_is_zero`; the feature stays available in `src/features.py`.

## Runs

| Task | Model | Sweep run (`results/runs/`) |
|---|---|---|
| Classification | Random forest | `2026-12-19T19-44-05` |
| Classification | Hist gradient boosting (runner-up) | `2026-12-19T19-54-30` |
| Regression | Lasso | `2026-12-19T20-00-46` |
| Regression | Elastic net (runner-up) | `2026-12-19T20-01-12` |

Training is deterministic (one `seed`): `python main.py train` reproduces these runs exactly (same scores, params and
threshold) and saves the final models to `models/`. `results/` is not in the repository; `python main.py sweep`
recreates the runs, under new timestamps.

The final models are trained with `models.classification.type: "random_forest"` and `models.regression.type: "lasso"`:

```bash
python main.py train --task classification
python main.py train --task regression
python main.py predict
```
