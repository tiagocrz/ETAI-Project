"""
CV splitters, picked by `cv.strategy`. The same splitter serves the outer and inner loops of nested CV
and the threshold tuning, so both strategies run the same training flow:
  - stratified_group: StratifiedGroupKFold on customer_id (customers appear in several rows);
  - time_series: expanding-window folds in date order (the test set holds later purchases), with an
    optional train-validation gap in days (`cv.time_gap`).
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, TimeSeriesSplit


class TimeGapSplit:
    """
    Expanding-window folds in date order. With `gap_days` > 0, training rows dated less than `gap_days`
    before the first validation date are dropped, like the gap between train.csv and test.csv
    (TimeSeriesSplit's own `gap` counts rows, not days). Rows without a date are left out of every fold.

    Holds the purchase dates of all training rows and looks them up by X's index, so it works on any
    subset of the rows (the outer-training part in nested CV) and returns positions within that subset.
    """

    def __init__(self, dates: pd.Series, n_splits: int, gap_days: int):
        self.dates = pd.to_datetime(dates)
        self.n_splits = n_splits
        self.gap_days = gap_days

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X, y=None, groups=None):
        dates = self.dates.loc[X.index].to_numpy()
        dated = np.flatnonzero(~np.isnat(dates))
        order = dated[np.argsort(dates[dated], kind="stable")]  # positions sorted by date
        gap = np.timedelta64(self.gap_days, "D")
        for train_pos, val_pos in TimeSeriesSplit(self.n_splits).split(order):
            train_idx, val_idx = order[train_pos], order[val_pos]
            train_idx = train_idx[dates[train_idx] <= dates[val_idx].min() - gap]
            self._check_fold(train_idx, y, len(X))
            yield train_idx, val_idx

    def _check_fold(self, train_idx, y, n_rows: int):
        """Fails clearly when the gap leaves a fold with no training rows or with one class only."""
        if len(train_idx) == 0:
            problem = "no training rows"
        elif y is not None and pd.Series(np.asarray(y)[train_idx]).nunique() < 2:
            problem = f"{len(train_idx)} training rows of one class only"
        else:
            return
        raise ValueError(
            f"Time split of {n_rows} rows into {self.n_splits} folds with a {self.gap_days}-day gap leaves a "
            f"fold with {problem}. Lower cv.n_splits / cv.inner_n_splits or set cv.time_gap: false.")


def _time_series(cfg: dict, dates: pd.Series, n_splits: int) -> TimeGapSplit:
    gap_days = cfg["cv"]["time_gap_days"] if cfg["cv"]["time_gap"] else 0
    return TimeGapSplit(dates, n_splits, gap_days)


_SPLITTERS = {
    "stratified_group": lambda cfg, dates, n_splits: StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=cfg["seed"]),
    "time_series": _time_series,
}


def build_cv(cfg: dict, dates: pd.Series, loop: str = "outer"):
    """
    The CV splitter named in `cfg["cv"]["strategy"]`, with `cv.n_splits` folds for the outer loop and
    `cv.inner_n_splits` (default: the same) for the inner loop and the threshold tuning. `dates` is the
    purchase date per row, aligned with X; only the time split uses it.
    """
    strategy = cfg["cv"]["strategy"]
    if strategy not in _SPLITTERS:
        raise ValueError(f"Unknown cv.strategy: {strategy}. Options: {list(_SPLITTERS)}")
    n_splits = cfg["cv"]["n_splits"] if loop == "outer" else cfg["cv"].get("inner_n_splits") or cfg["cv"]["n_splits"]
    return _SPLITTERS[strategy](cfg, dates, n_splits)
