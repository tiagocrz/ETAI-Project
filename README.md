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

## Comparing two runs
Every `train` run saves a record in `results/runs/` named by its timestamp (e.g. `2026-11-30T12-39-22.json`), so the files
sort by date, and adds one row to `results/runs_classification.csv`, which lists every run with its timestamp, model,
`cv_strategy`, `folds_id` and mean scores.
To compare two runs validation year by validation year:

```bash
python main.py compare --runs <run_a> <run_b> --metric f1
```

where `<run_a>` and `<run_b>` are the timestamps, e.g. `--runs 2026-11-30T12-39-22 2026-11-30T13-05-10`.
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
