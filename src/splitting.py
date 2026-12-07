"""
CV splitters, picked by `cv.strategy`. The same splitter serves the outer and inner loops of nested CV
and the threshold tuning. Folds are always time-ordered, because test.csv holds later purchases and a
shuffled split would train on purchases after the ones it validates:
  - time_series: expanding yearly folds (the test set holds later purchases): the last `n_splits`
    12-month blocks are validated in turn, each trained on all older years, with an optional
    train-validation gap in days (`cv.time_gap`).
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit


class TimeGapSplit:
    """
    Expanding yearly folds. Every row gets a 12-month block, counted back from the latest training date
    (0 = the most recent year), and TimeSeriesSplit runs over the sorted blocks with one block per
    validation fold: the last `n_splits` years are validated in turn, each trained on all older years.
    With `gap_days` > 0, training rows dated less than `gap_days` before the first validation date are
    dropped, like the gap between train.csv and test.csv (TimeSeriesSplit's own `gap` would count whole
    years). Rows without a date are left out of every fold.

    The blocks are numbered once, on all training rows, and looked up by X's index, so on any subset (the
    outer-training part in nested CV) a year still covers the same dates, and the positions returned are
    within that subset.
    """

    def __init__(self, dates: pd.Series, n_splits: int, gap_days: int):
        self.dates = pd.to_datetime(dates)
        self.blocks = np.floor((self.dates.max() - self.dates).dt.days / 365.25)  # NaN for rows without a date
        self.n_splits = n_splits
        self.gap_days = gap_days

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X, y=None, groups=None):
        dates = self.dates.loc[X.index].to_numpy()
        blocks = self.blocks.loc[X.index].to_numpy()
        years = np.unique(blocks[~np.isnan(blocks)])[::-1]  # oldest year first
        try:
            year_folds = list(TimeSeriesSplit(self.n_splits, test_size=1).split(years))
        except ValueError as error:
            raise ValueError(f"{len(years)} yearly blocks cannot give {self.n_splits} validation years plus a "
                             "training year. Lower cv.n_splits / cv.inner_n_splits.") from error
        gap = np.timedelta64(self.gap_days, "D")
        for train_years, val_years in year_folds:
            train_idx = np.flatnonzero(np.isin(blocks, years[train_years]))
            val_idx = np.flatnonzero(np.isin(blocks, years[val_years]))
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
            f"Yearly time split of {n_rows} rows into {self.n_splits} folds with a {self.gap_days}-day gap "
            f"leaves a fold with {problem}. Lower cv.n_splits / cv.inner_n_splits or set cv.time_gap: false.")


def _time_series(cfg: dict, dates: pd.Series, n_splits: int) -> TimeGapSplit:
    gap_days = cfg["cv"]["time_gap_days"] if cfg["cv"]["time_gap"] else 0
    return TimeGapSplit(dates, n_splits, gap_days)


_SPLITTERS = {
    "time_series": _time_series,
}


def build_cv(cfg: dict, dates: pd.Series, loop: str = "outer"):
    """
    The CV splitter named in `cfg["cv"]["strategy"]`, with `cv.n_splits` folds for the outer loop and
    `cv.inner_n_splits` (default: the same) for the inner loop and the threshold tuning. `dates` is the
    purchase date per row, aligned with X.
    """
    strategy = cfg["cv"]["strategy"]
    if strategy not in _SPLITTERS:
        raise ValueError(f"Unknown cv.strategy: {strategy}. Options: {list(_SPLITTERS)}")
    n_splits = cfg["cv"]["n_splits"] if loop == "outer" else cfg["cv"].get("inner_n_splits") or cfg["cv"]["n_splits"]
    return _SPLITTERS[strategy](cfg, dates, n_splits)
