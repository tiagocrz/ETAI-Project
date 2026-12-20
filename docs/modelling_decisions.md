# Modelling decisions (notebooks 02-07)

Conclusions from notebooks 02-07 that back the settings in `config.yaml`. Other decision files: EDA and cleaning in
`docs/eda_decisions.md`, bin edges in `docs/binning_decisions.md`, final models in `docs/final_model_decision.md`.

## 1. Validation design (`notebooks/02_splitting-and-evaluation.ipynb`)

Setting (`cv` in `config.yaml`): time-ordered yearly folds (`strategy: time_series`), the last 5 years validated in
the outer loop, 3 inner folds, a 90-day train-validation gap and a sliding 6-year window.

### Time-ordered folds
- `test.csv` holds purchases made after all of `train.csv`. A customer-grouped split (`StratifiedGroupKFold`, the
  first design) mixes the years, so it trains on purchases made after the ones it validates. Every loop (nested CV
  outer and inner, threshold tuning, final search) therefore uses time-ordered yearly folds (README, "How we got
  here").
- Rows without a purchase date cannot be placed in time and are left out of the time folds.

### Train-validation gap
- `cv.time_gap_days: 90`, equal to the target window by definition. A training row 90 days or fewer before a
  validation block has a label that depends on purchases inside that block, so it is left out of that fold's
  training part.
- Section 1 prints the outer folds: the gap between each fold's last training date and first validation date is
  91 days in every fold (a training row must be more than 90 days older than the first validation date).

### Window size (sections 2-3)
- Sliding (`cv.window_years: W`) vs expanding windows, compared for the random forest and gradient boosting on the
  same validation years, with fixed `params` from `config.yaml` and only the decision threshold tuned on the inner
  folds.
- The smallest window is 3 years: the inner loop needs at least 2 folds, so `inner_n_splits` becomes
  `min(inner_n_splits, W - 1)`.
- Mean F1 with the 90-day gap: random forest best with 7 years (0.746; expanding 0.740, 6 years 0.733); gradient
  boosting best with 5 years (0.738; expanding 0.729, 6 years 0.724). 3 years is the worst for both. From 5 years
  on, the means stay within 0.02, against a std over years of 0.024-0.047.
- `config.yaml` uses `cv.window_years: 6`, chosen from an earlier run of this test made before the strict gap, where
  6 years was best for both models. Older years also behave differently: the return rate per prior-purchase count
  falls 10-20 points in later years (`docs/binning_decisions.md`).
- 6 years is kept: from 5 years on the differences are below the spread over validation years, so the setting is
  not re-chosen on a comparison this noisy. Weak point: for the random forest, 7 years never does worse than 6 in
  any validation year and is clearly better in 2022 (0.712 vs 0.678) and in the most recent year (0.792 vs 0.766).

### No holdout
- `test.csv` has no labels. Nested CV (tuning and threshold tuning inside each outer fold) gives the performance
  estimate, so every labelled row is used.

## 2. Feature engineering and binning (`notebooks/03_feature_engineering.ipynb`)
- Trees find their own cut points, so binning mainly serves linear models, interpretability, and capping features
  that keep growing over time (test rows above the training range).
- Bin edges are chosen on the years before the first validation year only, then checked on the later years. Edges
  chosen from the labels of every row would make the nested-CV estimate slightly optimistic, and a pattern present in
  only one period does not justify a bin.
- Criteria per feature: `rate_range` (near 0: no signal), `monotonic` (cap the top rather than bin),
  `biggest_jump` / `jump_at` (a single large jump supports a cut or flag), `mergeable_pairs` (overlapping 95%
  intervals: merge), `late_rate_corr` (low or negative: pattern not stable over time), `test_above_train_max` (high:
  open top bin or capping).
- Final edges and reasons: `docs/binning_decisions.md`.

## 3. Feature selection (`notebooks/04_feature_selection.ipynb`)
- `VoteSelector`: a column is kept when at least `min_votes` of 3 methods choose it (random forest importance, mutual
  information, L1). `selection.params.min_votes: 2`, tuned between 1 and 3 together with the model.
- The notebook fits the selector once, only to inspect the votes. Scoring a model on columns chosen with the same
  rows would leak; the performance estimate comes from `main.py train`, where the selector is
  refitted inside each fold.
- Input: 142 columns after preprocessing (32 raw columns, 4286 rows in the 6-year window). One-hot encoding produces
  most of them: `transport_method` 53, the 7 binned features 37, numeric columns 31.
- Votes on the final rows: 33 of 142 kept (16 numeric, 15 bin levels, 2 category levels). 10 columns get 3 votes,
  23 get 2, 14 get 1, 95 get none. Past spend and purchase counts are kept; only 2 of 74 category levels survive and
  all 53 `transport_method` levels are dropped.
- These counts use `min_votes: 2`. The final search chose `min_votes: 1` for both models (`docs/final_model_decision.md`),
  so the final random forest receives the 47 columns with at least one vote (the 33 above plus the 14 with one), and
  the final Lasso 78 columns (its own votes for spend), of which its L1 penalty keeps 36.
- Stability over the 5 outer folds: 22 columns are kept in every fold (all 22 also kept on the final rows), 123 are
  never kept. 7 of the 33 final columns are kept in 2 or fewer folds (`N_ Detalhes`, salesperson
  `VLOOKUP Master 4`, and bin levels of `prior_mean_gap_days`, `purchase_count_180d` and `gap_regularity`): the
  borderline choices.
- `random_noise` is left out of the final feature set (README; EDA 7.5).

## 4. End-of-data check (`notebooks/05_end_of_data_check.ipynb`)
- The last purchase in `train.csv` is on 2025-02-15 and the targets look 90 days ahead, so the last ~90 days of
  `train.csv` may have cut-off target windows.
- Checks: the last two years in 30-day steps, and the last 90 days against the same calendar days (18 Nov to 15 Feb)
  in earlier years, to separate a cut-off from seasonality.
- Return rate: in line with the same season in earlier years, so the return labels are complete and these rows stay
  in classification training.
- Spend: cut short. About half of the returners have no spend, and the median is well below the same season. Rows
  within 90 days of the last training date are left out of regression training only
  (`data.regression_drop_last_days: 90`).

## 5. Regression (`notebooks/06_regression.ipynb`)

### Drivers of spend (Spearman, among returners)
- Past spend: spend per tenure day, `spend_365d`, `spend_180d` and `prior_total_spend` reach 0.52-0.62, against
  0.33-0.39 with returning.
- Purchase frequency: about 0.4 with both targets.
- Weak on their own: the current order (`Total Bruto` 0.18) and the calendar and rhythm features (`order_vs_usual`,
  `recency_ratio`, `end_of_month`).

### Selector votes
- 19 columns kept for spend against 33 for returning. Past-spend columns are kept for both.
- Spend only: `month`, `count_trend_90d` and one salesperson. Returning only: the purchase-count, mean-gap and
  gap-regularity bins, `spend_90d`, `N_ Detalhes`, `prior_min_purchase_value` and another salesperson.
- `month` gets all 3 votes despite a rank correlation of 0.08: its relation with spend is seasonal, not monotonic.
- The selector adapts to each task, so no regression-only feature list is needed.

### Window size
- Random forest: mean RMSE 2,102-2,135 across windows (best with 7 years), while RMSE varies by about 1,000 between
  validation years.
- Gradient boosting: best with 4 years (RMSE 2,108, R² 0.38), worst with 3 years (2,193); 6 years gives 2,168.
- The test does not single out 6 years for regression; `cv.window_years: 6` is shared with classification.

### Residuals (final Lasso run, 2026-12-19T22:08:58, out-of-fold over 5 validation years)
- Predictions are pulled toward the mean: deciles 1-5 of actual spend are over-predicted by €650-950 on average, and
  the top tenth (actual spend about €8,800) is under-predicted by about €3,600. MAE grows from €690-980 (deciles 1-7)
  to €3,900 (decile 10).
- The 5 customers with the largest errors hold 21% of the rows but 67% of the squared error. Four of them are large
  spenders who also appear in `test.csv` (227020, 258332, 755628, 864223), so dropping them from training as outliers
  would hurt RMSE.
- 28 out-of-fold predictions are negative; `predict` clips spend at 0 (`src/predict.py`).

### Target transform: log1p, tried and rejected
- Spend has a long right tail (EDA 2.4-2.5), so the regressor was also trained on log(1 + spend), with predictions
  turned back into euros (a `target_transform: log1p` option, added on 18 Dec).
- Tested on a random forest, against the same random forest on spend in euros, in an early run of the pipeline (before
  the strict gap and the final feature set). The log target was worse on every metric:

  | Random forest | RMSE | MAE | R² |
  |---|---|---|---|
  | Spend in euros | **2,345 €** | **1,233 €** | **0.452** |
  | log1p target | 2,587 € | 1,267 € | 0.334 |

- A likely reason: turned back into euros, a model fitted on the log scale predicts close to the typical customer
  rather than the average one, so it under-predicts the big spenders, which is what RMSE punishes most and what R²
  measures against.
- The option was removed and the regressor learns spend in euros. It was not re-run for Lasso: the same pull would hit
  the big spenders that already carry most of its error (residuals above), and putting the spend inputs on a log-like
  scale also made Lasso worse (Yeo-Johnson check, `docs/final_model_decision.md`).

### Coherence with classification
The two models are one tool, used when no label exists yet: the business sees a purchase and wants to know whether
the customer will come back and, if so, how much they will spend. So the regressor answers "how much will this
customer spend in the next 90 days if they return?", and the classifier decides who gets that answer.

- **Prediction:** spend is predicted only for rows the classifier predicts will return (`predict_both()` in
  `src/predict.py`, used by `predict` and the client). Nobody else gets a spend.
- **Training:** the regressor learns from customers who actually returned (`repeat_purchase_90d == 1`, spend
  recorded, and not in the last 90 days of `train.csv`; `regression_rows` in `src/data.py`). Spend only exists for
  them, and training on the classifier's predictions instead would tie the regressor to one classifier and threshold.
- **Evaluation:** the regressor is scored on actual returners in the outer folds of nested CV (RMSE, MAE, R²), as the
  brief grades it. This measures the spend answer on its own, separately from the return decision.
- **What follows:** a customer wrongly predicted to return still gets a spend, which should be read as "if they
  return"; a customer wrongly predicted not to return gets none. Spend is clipped at 0 € because a linear model can
  predict below it (28 negative out-of-fold predictions in the final Lasso run).

## 6. Model comparison (`notebooks/07_model_comparison.ipynb`)
- Final models: random forest (F1 0.754 ± 0.030) and Lasso (RMSE 2,007 ± 278 €), from nested-CV scores of the sweep.
  Decision procedure, runner-ups and year-by-year comparison: `docs/final_model_decision.md`.
- The notebook also shows the calibration of the best classifier's out-of-fold probabilities and the regressor's mean
  error per decile of actual spend.
