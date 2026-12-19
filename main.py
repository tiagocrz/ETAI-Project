"""
Command-line entry point. Parses arguments, loads the config and calls src/. No logic here.

    python main.py train --task classification [--config configs/dev.yaml]
    python main.py train --task regression [--config configs/dev.yaml]
    python main.py predict [--config configs/dev.yaml]
    python main.py sweep [--task classification|regression|both] [--models svm catboost] [--config configs/dev.yaml]
    python main.py compare --runs <timestamp_a> <timestamp_b> [--metric f1] [--config configs/dev.yaml]
"""
import argparse
from pathlib import Path

import yaml

from src.evaluate import compare_runs
from src.predict import run_predict
from src.sweep import sweep
from src.train import train

ROOT = Path(__file__).resolve().parent
BASE_CONFIG = ROOT / "config.yaml"


def deep_merge(base: dict, override: dict) -> dict:
    """Returns `base` updated with `override`: nested dicts merge key by key, lists and scalars replace."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str = None) -> dict:
    """Loads config.yaml and, if `path` is another file, deep-merges it on top as an override."""
    with open(BASE_CONFIG) as f:
        cfg = yaml.safe_load(f)
    if path and Path(path).resolve() != BASE_CONFIG:
        with open(path) as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    return cfg


TASK_OVERRIDE_KEYS = {"features", "preprocessing", "selection", "cv"}  # data, targets, output, seed stay shared


def task_config(cfg: dict, task: str) -> dict:
    """
    The config one task trains with: `task_overrides[task]` deep-merged on top (same rules as the files in
    configs/), so e.g. the regressor can use other features or preprocessing than the classifier. The
    `task_overrides` block itself is dropped, so the saved meta and config hash hold exactly what the model used.
    """
    overrides = (cfg.get("task_overrides") or {}).get(task) or {}
    not_allowed = set(overrides) - TASK_OVERRIDE_KEYS
    if not_allowed:
        raise ValueError(f"task_overrides.{task} may only set {sorted(TASK_OVERRIDE_KEYS)}, not {sorted(not_allowed)}")
    merged = deep_merge(cfg, overrides)
    merged.pop("task_overrides", None)
    return merged


def parse_args():
    parser = argparse.ArgumentParser(description="ETAI project: repeat purchase and spend prediction.")
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="cross-validate, fit on all training rows and save the model")
    train_parser.add_argument("--task", choices=["classification", "regression"], required=True)
    train_parser.add_argument("--config", default=str(BASE_CONFIG))

    predict_parser = commands.add_parser("predict", help="load the saved models and write the Kaggle and regression CSVs")
    predict_parser.add_argument("--config", default=str(BASE_CONFIG))

    sweep_parser = commands.add_parser("sweep", help="train every model of sweep.<task> in turn (see config.yaml)")
    sweep_parser.add_argument("--task", choices=["classification", "regression", "both"], default="both")
    sweep_parser.add_argument("--models", nargs="+", metavar="MODEL",
                              help="only these models of the sweep lists, e.g. to resume an interrupted sweep")
    sweep_parser.add_argument("--config", default=str(BASE_CONFIG))

    compare_parser = commands.add_parser("compare", help="fold-by-fold comparison of two runs on the same folds")
    compare_parser.add_argument("--runs", nargs=2, required=True, metavar="TIMESTAMP",
                                help="timestamps of two runs, e.g. 2026-11-30T12-39-22 (see results/runs/)")
    compare_parser.add_argument("--metric", default="f1")
    compare_parser.add_argument("--config", default=str(BASE_CONFIG))
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.command == "train":
        train(args.task, task_config(cfg, args.task))
    elif args.command == "predict":
        run_predict(cfg)
    elif args.command == "sweep":
        tasks = ["classification", "regression"] if args.task == "both" else [args.task]
        for task in tasks:
            sweep(task, task_config(cfg, task), args.models)
    elif args.command == "compare":
        compare_runs(cfg, *args.runs, args.metric)


if __name__ == "__main__":
    main()
