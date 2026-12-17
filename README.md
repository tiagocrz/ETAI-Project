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

## Running the pipeline
Put the four CSVs in `data/raw/`, then from the repo root:

```bash
python main.py train --task classification   # CV scores, then saves models/classification.joblib
python main.py predict                        # writes results/submission_classification.csv (Kaggle format)
```

Add `--config configs/dev.yaml` to either command for a fast smoke run (writes to `models/dev`, `results/dev`).
Settings live in `config.yaml`; files in `configs/` only override the keys that differ.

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

`config.yaml` holds the tree settings. For another kind of model, put the four keys in an override in `configs/`:

```yaml
preprocessing:
  structural_gaps: "constant_with_flags"
  numeric_transform: "yeo_johnson"
  numeric_imputer: "iterative"
  scaler: "standard"
```

- `keep_nan` needs `numeric_imputer: none`, and the pipeline raises an error otherwise: an imputer would also fill
  the gaps of first purchases, giving them a history they don't have.
- `constant_with_flags`: gaps that can't exist yet (days since the previous purchase on a first purchase, the gap
  columns with fewer than 2 prior purchases) get `-1`, plus the flags `is_first_purchase` and `no_prior_gap` (EDA 6.1).
- `yeo_johnson`: transforms the 21 skewed columns listed in `transform_columns`, chosen in EDA 7.4 (skewness above 1,
  and the transform brings it within -1 to 1). Each column gets its own strength (lambda), fitted on each fold. It
  runs before the imputer, so the gaps are filled on the transformed scale. If a column leaves `features.numeric`,
  remove it from `transform_columns` too (the pipeline names it in an error).
- `iterative`: predicts each remaining gap from all the other numeric columns. In EDA 9.2 it guessed hidden values
  with 21-46% of the median's error (KNN was worse than the median). It is seeded with `seed`.
- Categorical gaps get the most frequent level (EDA 9.3). Levels never seen in training, such as the commercial
  zones that only appear in test, are ignored by the encoder.
- No `_was_missing` flags: a gap does not change the return rate (EDA 6.4).

### Columns left out
- `Total Liquido`, `Total a Pagar` and `prior_mean_purchase_value`: exact combinations of other columns (EDA 4.1-4.2).
- `document_series`: it records when a purchase was made (Series 2 since 2022) and has the same return rate in
  every series (EDA 7.3).
- `clientes.csv`: no column is joined (`data.clientes_columns: []`). The table holds identifiers and an empty
  column, and no candidate improves grouped CV (EDA 10).
