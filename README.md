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

## Comparing two runs
Every `train` run saves a record in `results/runs/` named by its timestamp (e.g. `2026-11-30T12-39-22.json`), so the files
sort by date, and adds one row to `results/runs_classification.csv`, which lists every run with its timestamp, model,
`cv_strategy`, `folds_id` and mean scores.
To compare two runs validation year by validation year:

```bash
python main.py compare --runs <run_a> <run_b> --metric f1
```

where `<run_a>` and `<run_b>` are the timestamps as listed in `runs_classification.csv`, e.g.
`--runs 2026-11-30T12:39:22 2026-11-30T13:05:10`.
Add `--config configs/dev.yaml` to compare runs saved in `results/dev/runs/`.

`--metric` is any metric in `cv.metrics` (default `f1`). The output is one row per validation year with both
scores and their difference (first − second), then the mean difference and in how many years the first run scores
higher. There is no p-value: the yearly folds are few and ordered in time, so read whether one run is better in
every period or only in some.

The comparison only works when both runs were validated on the same rows, i.e. they share the same `folds_id`
(same `cv.n_splits` and cleaned data). Check this in `runs_classification.csv`. How the runs *trained* may differ:
comparing a sliding-window run (`cv.window_years: 3`) with an expanding one (`cv.window_years: null`) is how to test
whether dropping older years helps, and `compare` prints that line ("Training differs: …") when it applies.

To compare two models, change only the model or its settings in `config.yaml` between the two `train` runs.
