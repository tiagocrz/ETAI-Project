# ETAI-Project
This repository contains the group project made for the course of Exploratory Topics in Artificial Intelligence (ETAI) that is part of the MDSAA @NOVAIMS


## Creating the virtual environment

### MacOS/ Linux
python3.11 -m venv .venv

source .venv/bin/activate

### Windows
py -3.11 -m venv .venv

.\.venv\Scripts\Activate.ps1

## Installing the requirements
Python 3.11.

pip install -r requirements.txt

On macOS, LightGBM and XGBoost also need OpenMP: `brew install libomp`.

## Running the pipeline
Put the four CSVs in `data/raw/`, then from the repo root:

```bash
python main.py train --task classification   # CV scores, then saves models/classification.joblib
python main.py train --task regression       # CV scores, then saves models/regression.joblib
python main.py predict                        # writes the Kaggle CSV and the regression CSV
python main.py explain                        # explains both saved models, predicts test.csv for the interface
python main.py client --input examples/returning_customer.csv   # one purchase (see "Client")
python main.py serve                          # the interface at http://127.0.0.1:8000 (see "Interface")
python main.py sweep                          # trains every model of the sweep lists, both tasks (see "Model sweep")
```

`predict` writes `results/submission_classification.csv` (Kaggle format: `ID, repeat_purchase_90d`, every test
row) and, once a regression model is saved, `results/submission_regression.csv` (`ID, repeat_purchase_90d,
spend_next_90d`, only the rows predicted to return).

### Client
`python main.py client --input <file>` takes one purchase, a one-row CSV with the columns of `test.csv` (or a JSON
object), and prints the chance of buying again within 90 days, the decision, and for expected returners the spend
with a range (80% of real spends fall inside on average; next to each range, the share that fell inside for past
forecasts of that size) and the expected value (chance × spend), the reasons behind both predictions (SHAP) and a suggested
action. Only `customer_id` and `purchase_date` are required; blank amounts are imputed by the pipeline.
- **Returning customer** (`customer_id` in `train.csv`): history given in the row is used as it is. If every history
  column is blank, it is rebuilt from their latest training purchase (one more purchase, its amount added, days since
  it and tenure from the dates, the 30/90/180/365-day windows recounted from their training purchases).
- **New customer**: blank history means a first purchase (no earlier purchases, no spend).

`examples/` holds four purchases: `returning_customer.csv` (a test purchase with its history),
`returning_customer_no_history.csv` (the same with the history blank), `new_customer.csv` (a first purchase of a
customer not in train) and `unseen_purchase.csv` (an invented purchase, not in `test.csv`).

The spend range comes from the out-of-fold errors of the regressor's nested CV (split-conformal; Lei et al., 2018,
*Journal of the American Statistical Association*), so `client` and `explain` need the run record `train` saved.

### Interface
`python main.py serve` opens the interface in the browser. It runs on this computer only (`127.0.0.1`, port in
`config.yaml` under `interface`), with Python's standard library, and stops with Ctrl+C. Desktop only (at least 1024 px wide). Run `explain` first: it
writes `results/explain.json` and `results/dashboard.json`, which the pages read.
- **Overview** and **Customers**: every `test.csv` purchase is predicted on its own (as in `predict`); each customer
  is shown by their latest test purchase, picked only for display, after predicting.
- **New purchase**: pick a training customer and type the purchase (blank fields are filled from their history or
  imputed), or upload a one-row CSV such as those in `examples/`. Both go through the same code as `client`.
- **Why customers return**: the global SHAP importance of both models, the calibration of the chance (Brier score;
  Brier, 1950, *Monthly Weather Review*) and the coverage of the spend range per validation year.

Add `--config configs/dev.yaml` to any command for a fast smoke run (writes to `models/dev`, `results/dev`).
Settings live in `config.yaml`; files in `configs/` only override the keys that differ.

## How we got here
The main decisions, in the order they were made, and where the evidence for each one is.

1. **Exploration and cleaning** (`notebooks/01_eda.ipynb`, reasons in `docs/eda_decisions.md`). Impossible values
   (the `1e9` code, the `-4` code, values above their upper bound) become NaN; the two gap columns are recovered
   exactly where the row allows it; columns that only repeat others and `document_series` are dropped; the remaining
   gaps are random (MCAR) and are imputed inside the Pipeline; no `clientes.csv` column is joined; extreme and unusual
   purchases are real and stay as they are. Details in "Cleaning and preprocessing" below.
2. **Validation** (`notebooks/02_splitting-and-evaluation.ipynb`, `src/splitting.py`). We started with
   customer-grouped CV (`StratifiedGroupKFold`), since customers repeat across rows. But `test.csv` holds purchases made
   after all of `train.csv` (EDA 2.2), and a grouped split mixes the years, so it trains on purchases that come after
   the ones it validates. Every loop (nested CV, tuning, threshold) therefore uses time-ordered yearly folds: each of
   the last 5 years is validated on a model trained on the years before it.
   - **Yearly blocks:** the final model is trained once and then predicts all of `test.csv`, about 16.5 months
     (2025-05-24 to 2026-10-06) starting about 3 months after the last training purchase (2025-02-15). Each fold does
     the same: one model, trained once, predicts a whole year that starts more than 90 days after its training data.
     Shorter blocks would imitate retraining every month, which is not how test is predicted. The last test months
     are up to about 20 months after training, further ahead than any validation year looks (about 3-15 months), so
     the CV score is probably a little optimistic for them.
   - **90-day gap:** the target looks 90 days ahead, so a training purchase 90 days or fewer before a validation year
     has a label that depends on purchases inside that year (a purchase exactly 90 days later still counts). Those rows are left out of that fold's training part.
   - **Sliding 6-year window:** each fold, and the final model, trains only on the 6 most recent years. Notebook 02
     (sections 2-3) compares window sizes without tuning: from 5 years on, mean F1 stays within 0.02 across windows,
     less than the 0.024-0.047 std over validation years, so no window clearly wins; 3 and 4 years are clearly worse.
     We keep a sliding window rather than expanding because older years behave differently: the return rate per
     prior-purchase count falls 10-20 points in later years (`docs/binning_decisions.md`). We keep 6 years, chosen in
     an earlier run of the test, rather than switching to whichever window comes out on top in a comparison this
     noisy.
3. **Feature engineering** (`notebooks/03_feature_engineering.ipynb`, `src/features.py`). Ratios, trends and calendar
   features computed from each row's own columns, and bins (`docs/binning_decisions.md`). Five raw columns
   (`days_since_previous_purchase`, `prior_mean_gap_days`, `purchase_count_90d/180d/365d`) reach the model only
   through their bins. The calendar features use the season, which repeats every year, not absolute time like the
   dropped `document_series`.
4. **Feature selection** (`notebooks/04_feature_selection.ipynb`, `src/selection.py`). A vote of three methods (random
   forest importance, mutual information, L1), refitted inside every fold; how many votes a column needs is tuned with
   the model. `random_noise` carries no information (EDA 7.5): it served as a check while the selector was built, and is
   left out of the final feature set.
5. **Tuning and decision threshold** (`src/tuning.py`). Optuna searches the model and selector settings inside nested
   CV, so the reported scores are not the ones the search chose; the decision threshold is the F1-best cut on the
   inner folds.
6. **Explainability and open-ended analysis** (`notebooks/08_explainability.ipynb`, `src/explain.py`, reasons in
   `docs/explainability_decisions.md`). Both final models explained globally (permutation importance over the time
   folds, SHAP) and for single purchases (SHAP waterfalls, LIME). The open-ended part checks, on the out-of-fold predictions, whether the outputs can be used for
   decisions: the chance is well calibrated (Brier 0.189, below always predicting the return rate in every validation
   year; Brier, 1950, *Monthly Weather Review*); the 80% spend range (split-conformal; Lei et al., 2018) holds year by
   year but is too narrow for the largest customers; and the classifier is reliable for customers with 5 or more
   earlier purchases (F1 0.79) but barely beats a constant for new and young ones.

## Cleaning and preprocessing
The data is prepared in two stages, and which stage a step belongs to matters:

- **Cleaning** (`src/cleaning.py`, settings under `cleaning`): fixed rules that look at one row at a time and learn
  nothing from the data. They run once, before CV, and the same code runs on train, test and client input.
- **Preprocessing** (`src/preprocessing.py`, settings under `preprocessing`): everything that learns from the data
  (transform, imputer, scaler, encoder). It lives inside the Pipeline, so it is fitted again on the training rows of
  each CV fold and saved in `models/<task>.joblib`.

The reason for each rule is in `notebooks/01_eda.ipynb`; the section numbers are given in brackets below.
The longer reasoning behind each decision is in `docs/eda_decisions.md`, which uses the same section numbers.

### What cleaning does, in order
1. **Types:** the purchase date becomes a date, and count columns become float in every file.
2. **Placeholders:** the impossible value `1e9` becomes NaN (EDA 3.3).
3. **Invalid values** (`validity_rules`): values outside their possible range become NaN, e.g. the `-4` code in the
   day columns, or `spend_365d` below 0 or above `prior_total_spend` (EDA 4.1-4.2).
4. **Exact recovery** (`recover_gap_identity`): `days_since_previous_purchase` and `prior_mean_gap_days` are filled
   from each other, tenure and the prior purchase count, wherever the row has those values. Rows that don't keep
   their gap for the imputer (EDA 9.1).
5. **Structural zeros** (`structural_zeros`): history values that can't exist yet but mean 0 (no earlier spend, no
   spread with one value) are filled with 0 (EDA 6.1).

Training only (`src/train.py`): duplicates and the 65 rows with no feature values are dropped. Data to predict never
loses a row.

### Preprocessing settings by model type
| Setting | Tree models (random forest, XGBoost, LightGBM, HistGradientBoosting) | Other models (logistic/linear regression, KNN, SVM, neural networks) |
|---|---|---|
| `structural_gaps` | `keep_nan` | `constant_with_flags` |
| `numeric_transform` | `none` | `yeo_johnson` |
| `numeric_imputer` | `none` | `iterative` |
| `scaler` | `none` | `standard` |
| `categorical_imputer` | `most_frequent` | `most_frequent` |

`config.yaml` uses `constant_with_flags`, the `iterative` imputer and the `standard` scaler, which work for every
model (trees only use the order of the values, so scaling changes nothing for them). Tree models that handle NaN can
also use `keep_nan` with `numeric_imputer: none` (see below). Linear models, SVM and KNN can also use
`numeric_transform: "yeo_johnson"`.

- `keep_nan` needs `numeric_imputer: none`, and the pipeline raises an error otherwise: an imputer would also fill
  the gaps of first purchases, giving them a history they don't have. It works with `selection.type: vote` (its
  mutual-information and L1 voters vote on a median-filled copy; the model still gets the NaN) or `passthrough`,
  not with `rfe`, whose linear model can't take NaN (the pipeline raises an error).
- `constant_with_flags`: values that can't exist yet get `-1`, plus the flags `is_first_purchase` and `no_prior_gap`
  (EDA 6.1). The columns are listed in `structural_gap_min_prior` with the fewest prior purchases they need:
  `prior_std_gap_days` and the engineered ratios that need history (`recency_ratio` needs 2 prior purchases,
  `spend_per_tenure_day` and `order_vs_usual` need 1). Only columns that reach the model are filled: one used only
  through its bin (`days_since_previous_purchase`, `prior_mean_gap_days`) keeps its NaN, which becomes the bin's
  missing group.
- `yeo_johnson`: transforms the 16 skewed columns listed in `transform_columns`, chosen in EDA 7.4 (skewness above 1,
  and the transform brings it within -1 to 1). Each column gets its own strength (lambda), fitted on each fold. It
  runs before the imputer, so the gaps are filled on the transformed scale. If a column leaves `features.numeric`,
  remove it from `transform_columns` too (the pipeline names it in an error).
- `iterative`: predicts each remaining gap from all the other numeric columns. In EDA 9.2 it guessed hidden values
  with 21-46% of the median's error (KNN was worse than the median). It is seeded with `seed`.
- Categorical gaps get the most frequent level (EDA 9.3). Levels never seen in training, such as the commercial
  zones that only appear in test, are ignored by the encoder.
- No `_was_missing` flags: a gap does not change the return rate (EDA 6.4).

### Outliers
Nothing is removed, capped or added (EDA 11):

- Impossible values are handled by the cleaning rules above, so every value left is a possible one. The extreme
  values are spread over many customers or belong to the heaviest customers, and the most unusual purchases found by
  two anomaly detectors (Isolation Forest, LOF) break no rule.
- No row is dropped, not even from training: they are real purchases, test holds the same kind, and every test row
  needs a prediction.
- No column is capped: tree models only use the order of the values. For the linear regressor, pulling the tails in
  with `yeo_johnson` was tested and made Lasso worse (`docs/final_model_decision.md`), so the long tails stay as they
  are.
- No anomaly score is added as a feature: it barely relates to whether a customer returns, and what it does relate to
  (first purchases) is already a feature.
- `Custo` stays as it is where it is 0 (7.5% of train rows: not recorded, or no cost) or above the net amount (0.6%,
  a sale at a loss). Both are possible, and the 0 carries signal that an imputed cost would lose.

### Columns left out
- `Total Liquido`, `Total a Pagar` and `prior_mean_purchase_value`: exact combinations of other columns (EDA 4.1-4.2).
- `document_series`: it records when a purchase was made (Series 2 since 2022) and has the same return rate in
  every series (EDA 7.3).
- `clientes.csv`: no column is joined (`data.clientes_columns: []`). The table holds identifiers and an empty
  column, and no candidate gives a gain outside the noise in time-ordered CV (EDA 10).

## Regression
The regressor predicts `spend_next_90d` for customers who return. It trains only on rows that returned and have a
known spend, and it leaves out purchases from the last `data.regression_drop_last_days` (90) days of `train.csv`,
because their spend windows run past the end of the data (`notebooks/05_end_of_data_check.ipynb`). Classification
keeps those rows. Its scores (RMSE, MAE, R²) are computed in euros, on customers who actually returned.

- `models.regression.type`: `dummy` (mean baseline), `ridge`, `lasso`, `elastic_net`, `svr`, `decision_tree`,
  `random_forest`, `gradient_boosting`, `hist_gradient_boosting`, `xgboost`, `lightgbm`, `catboost`.
- `task_overrides.regression`: settings for the regressor only (`features`, `preprocessing`, `selection`, `cv`),
  merged on top of the config like the files in `configs/`. For example, ridge needs scaled inputs while the
  classifier does not: `task_overrides: {regression: {preprocessing: {scaler: "standard"}}}`.

Printed scores show RMSE and MAE as positive numbers. The run records, the scoreboard and `compare` keep
scikit-learn's names and signs (`neg_root_mean_squared_error` = −RMSE), so higher is always better.

## Choosing features
Raw columns are switched on or off in the `features.numeric` and `features.categorical` lists of `config.yaml`.
Engineered features live in `src/features.py`. To add one:

1. Write a function that takes the DataFrame and returns one numeric Series, using only that row's columns.
2. Add it to `_FEATURES` as `"name": (function, [raw columns it reads])`.
3. List `"name"` in `features.engineered` in `config.yaml`, or in an override in `configs/` to test it first.

The raw columns a feature reads are loaded even when they are not features themselves, so a level column can be left
out of `features.numeric` and still be used inside a ratio. The one column that must stay in `features.numeric` is
`prior_purchase_count` (with `structural_gaps: constant_with_flags`, it decides which rows have no history yet).

### Binning
`features.binning` in `config.yaml` adds a `<feature>_bin` column next to the original feature, one group per range,
with missing values (e.g. first purchases) in their own group, `-1`. The chosen cuts and their reasons are in
[docs/binning_decisions.md](docs/binning_decisions.md).

- `fixed`: business cuts, `feature: [edges]`. Each group runs from one edge (included) to the next, and the ends are
  open, so values beyond the training range still fall in the first or last group.
- `learned`: `n_bins` equal-sized groups whose edges are learned inside the pipeline on each training fold, so
  validation rows never shape them. The final edges are saved in `bin_edges` of `models/<task>_meta.json`.
- `encode`: `ordinal` keeps one ordered number per bin (fine for trees); `onehot` makes one 0/1 column per bin.
  **Use `onehot` with linear models**: an ordered number keeps a U-shape (e.g. `spend_90d_momentum`) a U-shape,
  which a linear model can't use.

A binned feature can be a raw column or an engineered one, and it is loaded or computed even when the original is
left out of `numeric` or `engineered`. To use only the bin, comment out the original; to leave a bin out, comment
out its line.

## Model sweep
`python main.py sweep` trains every model listed in `sweep.classification` and `sweep.regression` of `config.yaml`,
one after the other, each exactly as `python main.py train` would with that `models.<task>.type` (nested CV, then
tuning on all rows). Every run lands in `results/runs_<task>.csv` on the same folds, so
`notebooks/07_model_comparison.ipynb` can rank them. Each model is saved in `models/sweep/<task>/<model>/`, so the
final models in `models/` are not touched; after choosing, set `models.<task>.type` and run `python main.py train`
once more.

```bash
python main.py sweep --task classification          # one task (default: both)
python main.py sweep --models svm catboost          # only these models of the lists, e.g. to resume
python main.py sweep --config configs/dev.yaml      # fast smoke run
```

A model that fails is reported and the sweep carries on; the failed models are listed at the end.
`models.<task>.params` holds only the fixed settings the search does not tune (e.g. `n_jobs`, `verbose`); every
tuned hyperparameter and its range is in `tuning.search_spaces`.

## Comparing two runs
Every `train` run saves a record in `results/runs/` named by its timestamp (e.g. `2026-11-30T12-39-22.json`), so the files
sort by date, and adds one row to `results/runs_<task>.csv` (`runs_classification.csv` or `runs_regression.csv`), which lists every run with its timestamp, model,
`cv_strategy`, `folds_id` and mean scores.
The record also holds the out-of-fold predictions under `"oof"`: one entry per validated row, with its label in
`train.csv` (`row`), `customer_id`, `purchase_date`, `fold`, `y_true`, `y_pred` (probability of returning, or spend
in euros) and, for classification, the 0/1 `decision`. Read them with
`pd.DataFrame(load_run(cfg, "<timestamp>")["oof"])` (`load_run` is in `src/evaluate.py`; dates come back as text).

To compare two runs validation year by validation year:

```bash
python main.py compare --runs <run_a> <run_b> --metric f1
```

where `<run_a>` and `<run_b>` are the timestamps as listed in `runs_<task>.csv`, e.g.
`--runs 2026-11-30T12:39:22 2026-11-30T13:05:10`.
Add `--config configs/dev.yaml` to compare runs saved in `results/dev/runs/`.

`--metric` is any metric in `cv.metrics.<task>` of the runs' task (default `f1`; for regression use e.g. `--metric neg_root_mean_squared_error`). Both runs must be of the same task. The output is one row per validation year with both
scores and their difference (first − second), then the mean difference and in how many years the first run scores
higher. There is no p-value: the yearly folds are few and ordered in time, so read whether one run is better in
every period or only in some.

The comparison only works when both runs were validated on the same rows, i.e. they share the same `folds_id`
(same `cv.n_splits` and cleaned data). Check this in `runs_<task>.csv`. How the runs *trained* may differ:
comparing a sliding-window run (`cv.window_years: 3`) with an expanding one (`cv.window_years: null`) is how to test
whether dropping older years helps, and `compare` prints that line ("Training differs: …") when it applies.

To compare two models, change only the model or its settings in `config.yaml` between the two `train` runs.
