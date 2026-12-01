"""
Command-line entry point. Parses arguments, loads the config and calls src/. No logic here.

    python main.py train --task classification [--config configs/dev.yaml]
    python main.py predict [--config configs/dev.yaml]
    python main.py compare --runs <timestamp_a> <timestamp_b> [--metric f1] [--config configs/dev.yaml]
"""
import argparse
from pathlib import Path

import yaml

from src.evaluate import compare_runs
from src.predict import run_predict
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


def parse_args():
    parser = argparse.ArgumentParser(description="ETAI project: repeat purchase and spend prediction.")
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="cross-validate, fit on all training rows and save the model")
    train_parser.add_argument("--task", choices=["classification", "regression"], required=True)
    train_parser.add_argument("--config", default=str(BASE_CONFIG))

    predict_parser = commands.add_parser("predict", help="load the saved model and write the Kaggle CSV")
    predict_parser.add_argument("--config", default=str(BASE_CONFIG))

    compare_parser = commands.add_parser("compare", help="corrected paired t-test between two stratified_group runs")
    compare_parser.add_argument("--runs", nargs=2, required=True, metavar="TIMESTAMP",
                                help="timestamps of two runs, e.g. 2026-11-30T12-39-22 (see results/runs/)")
    compare_parser.add_argument("--metric", default="f1")
    compare_parser.add_argument("--config", default=str(BASE_CONFIG))
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.command == "train":
        train(args.task, cfg)
    elif args.command == "predict":
        run_predict(cfg)
    elif args.command == "compare":
        result = compare_runs(cfg, *args.runs, args.metric)
        print(f"{args.metric}: mean difference (first - second) {result['mean_diff']:+.4f}, "
              f"first wins {result['wins']} folds, t = {result['t']:.3f}, p = {result['p_value']:.4f}")


if __name__ == "__main__":
    main()
