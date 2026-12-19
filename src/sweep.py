"""
Model sweep: trains every model of `sweep.<task>` in turn, each exactly as `python main.py train` would with that
`models.<task>.type`, so all of them land in the scoreboard on the same folds and can be compared in
notebooks/07_model_comparison.ipynb. The final model is retrained afterwards with `python main.py train`.
"""
import copy
import time
import traceback

from src.models import _MODELS
from src.train import train


def models_to_sweep(task: str, cfg: dict, only=None) -> list:
    """
    The models of `sweep.<task>`, in config order, or only those also named in `only`. Fails before any
    training if a listed model is not in the registry, so a typo does not stop a long sweep halfway.
    """
    listed = cfg["sweep"][task]
    unknown = [name for name in listed if name not in _MODELS[task]]
    if unknown:
        raise ValueError(f"sweep.{task} lists unknown models {unknown}. Options: {list(_MODELS[task])}")
    return [name for name in listed if not only or name in only]


def sweep(task: str, cfg: dict, only=None):
    """
    Trains each model of `models_to_sweep` with `train()` on a copy of `cfg` whose `models.<task>.type` is that
    model and whose `models_dir` is <models_dir>/sweep/<task>/<model>, so the final models are never
    overwritten. A model that fails is reported and skipped, so one error does not lose the rest of the
    sweep; the failures are listed at the end.
    """
    models = models_to_sweep(task, cfg, only)
    if not models:
        print(f"No {task} models to sweep (sweep.{task}: {cfg['sweep'][task]}, --models: {only})")
        return
    print(f"Sweeping {len(models)} {task} models: {', '.join(models)}")
    failed = []
    for i, model_type in enumerate(models, start=1):
        run_cfg = copy.deepcopy(cfg)
        run_cfg["models"][task]["type"] = model_type
        run_cfg["output"]["models_dir"] = f"{cfg['output']['models_dir']}/sweep/{task}/{model_type}"
        print(f"\n{'=' * 30} [{i}/{len(models)}] {task}: {model_type} {'=' * 30}")
        start = time.time()
        try:
            train(task, run_cfg)
        except Exception:
            traceback.print_exc()
            failed.append(model_type)
        print(f"{model_type}: {(time.time() - start) / 60:.1f} min")
    print(f"\nSweep of {task} done: {len(models) - len(failed)} of {len(models)} models trained."
          + (f" Failed: {', '.join(failed)}" if failed else ""))
