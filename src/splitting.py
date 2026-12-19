"""
CV splitters, picked by `cv.strategy`. The same splitter serves the outer and inner loops of nested CV
and the threshold tuning. Folds are always time-ordered, because test.csv holds later purchases and a
shuffled split would train on purchases after the ones it validates:
  - time_series: yearly folds (the test set holds later purchases): the last `n_splits` 12-month blocks
    are validated in turn, each trained on all older years (expanding) or on the `cv.window_years` most
    recent ones (sliding), with an optional train-validation gap in days (`cv.time_gap`).
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit


class TimeGapSplit:
    """
    Yearly folds. Every row gets a 12-month block, counted back from the latest training date
    (0 = the most recent year), and TimeSeriesSplit runs over the sorted blocks with one block per
    validation fold: the last `n_splits` years are validated in turn, each trained on all older years
    or, with `window_years`, only on that many years right before it (sliding window).
    With `gap_days` > 0, training rows dated `gap_days` or fewer days before the first validation date are
    dropped (a purchase exactly 90 days later still counts as a return), like the gap between train.csv and
    test.csv (TimeSeriesSplit's own `gap` would count whole years). Rows without a date are left out of every
    fold.

    The blocks are numbered once, on all training rows, and looked up by X's index, so on any subset (the
    outer-training part in nested CV) a year still covers the same dates, and the positions returned are
    within that subset.
    """

    def __init__(self, dates: pd.Series, n_splits: int, gap_days: int, window_years: int = None):
        self.dates = pd.to_datetime(dates)
        self.blocks = year_blocks(self.dates)
        self.n_splits = n_splits
        self.gap_days = gap_days
        self.window_years = window_years

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X, y=None, groups=None):
        dates = self.dates.loc[X.index].to_numpy()
        blocks = self.blocks.loc[X.index].to_numpy()
        years = np.unique(blocks[~np.isnan(blocks)])[::-1]  # oldest year first
        try:
            # max_train_size counts blocks, so it keeps the `window_years` most recent years (None = all)
            year_folds = list(TimeSeriesSplit(self.n_splits, test_size=1, max_train_size=self.window_years)
                              .split(years))
        except ValueError as error:
            raise ValueError(f"{len(years)} yearly blocks cannot give {self.n_splits} validation years plus a "
                             "training year. Lower cv.n_splits / cv.inner_n_splits (with a sliding window, "
                             "inner_n_splits must be at most cv.window_years - 1).") from error
        gap = np.timedelta64(self.gap_days, "D")
        for train_years, val_years in year_folds:
            train_idx = np.flatnonzero(np.isin(blocks, years[train_years]))
            val_idx = np.flatnonzero(np.isin(blocks, years[val_years]))
            train_idx = train_idx[dates[train_idx] < dates[val_idx].min() - gap]  # strict: day 90 is in the label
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
            f"leaves a fold with {problem}. Lower cv.n_splits / cv.inner_n_splits, raise cv.window_years or set "
            "cv.time_gap: false.")


def year_blocks(dates: pd.Series) -> pd.Series:
    """12-month block of every row, counted back from the latest date (0 = most recent year; NaN = no date)."""
    dates = pd.to_datetime(dates)
    return np.floor((dates.max() - dates).dt.days / 365.25)


def describe_window(window_years) -> str:
    """'expanding window' or 'sliding 3-year window', for printed output and comparisons."""
    return f"sliding {window_years}-year window" if window_years else "expanding window"


def window_rows(cfg: dict, dates: pd.Series) -> pd.Series:
    """
    Rows the final model is trained on: all of them for the expanding window, or only those in the
    `cv.window_years` most recent yearly blocks, the same rule each CV fold follows, so the CV estimate
    describes the saved model. Rows without a date are kept only by the expanding window.
    """
    window = cfg["cv"].get("window_years")
    if not window:
        return pd.Series(True, index=dates.index)
    return year_blocks(dates) < window


def _time_series(cfg: dict, dates: pd.Series, n_splits: int) -> TimeGapSplit:
    gap_days = cfg["cv"]["time_gap_days"] if cfg["cv"]["time_gap"] else 0
    return TimeGapSplit(dates, n_splits, gap_days, cfg["cv"].get("window_years"))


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
