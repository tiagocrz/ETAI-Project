"""
Feature selection registry (the Pipeline's "select" step): a wrapper (rfe) and the VoteSelector, which
combines an embedded tree method, a filter (mutual information) and an embedded L1 model by majority vote.

The selector sits between "prep" and "model" in the Pipeline, so it is re-fitted on the training
rows of every CV fold: the validation rows never influence which columns are kept.

config.yaml:
    selection:
      type: "vote"          # passthrough | vote | rfe
      params: {min_votes: 2}
      search_spaces:        # optional, keyed by selector type; tuned together with the model
        vote: {min_votes: {type: int, low: 1, high: 3}}
"""
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import RFE, SelectorMixin, mutual_info_classif, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import validate_data


class VoteSelector(SelectorMixin, BaseEstimator):
    """
    Keeps the columns chosen by at least `min_votes` of three voters from different families, fitted on
    the training rows only:
      - a random forest (tree importances) votes for columns with above-average importance;
      - mutual information (a filter) votes for columns with above-average mutual information with y;
      - an L1-penalised linear model votes for columns whose coefficient it does not shrink to 0.
    One voter per family, so two similar models (e.g. two tree ensembles) cannot outvote the others.
    min_votes=1 keeps almost everything, 3 keeps only what all three agree on.

    `task` ("classification" / "regression") picks the matching models. The L1 voter standardises the
    columns itself, so the config can keep `scaler: "none"` and the L1 vote still compares columns fairly.

    NaN is allowed (`structural_gaps: keep_nan` with `numeric_imputer: none`, for NaN-native models): the forest
    votes on the data as it is, and only the mutual information and L1 voters, which can't take NaN, vote on a
    median-filled copy. The fill is used for voting only; the model after this step still gets the NaN.
    """

    def __init__(self, min_votes: int = 2, task: str = "classification", random_state=None):
        self.min_votes = min_votes
        self.task = task
        self.random_state = random_state

    def fit(self, X, y):
        """Counts the votes of the three voters for every column and stores the kept-column mask."""
        # records n_features_in_, so transform checks the column count; NaN allowed (see the class docstring)
        X, y = validate_data(self, X, y, ensure_all_finite="allow-nan")
        # median-filled copy for the voters that can't take NaN; keep_empty_features keeps the column count
        X_filled = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(X)
        if self.task == "classification":
            forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=20,
                                            random_state=self.random_state, n_jobs=-1)
            mutual_info = mutual_info_classif
            lasso = LogisticRegression(l1_ratio=1.0, C=0.01, solver="liblinear", random_state=self.random_state)
        else:
            forest = RandomForestRegressor(n_estimators=200, min_samples_leaf=20,
                                           random_state=self.random_state, n_jobs=-1)
            mutual_info = mutual_info_regression
            lasso = Lasso(alpha=0.01, max_iter=10000)

        importance = forest.fit(X, y).feature_importances_
        # 0/1 columns (one-hot levels, flags) are passed as discrete, so their mutual information is
        # counted exactly instead of being estimated as if they were continuous.
        binary = np.isin(X_filled, [0, 1]).all(axis=0)
        mi = mutual_info(X_filled, y, discrete_features=binary, random_state=self.random_state)
        # Regression: standardise the target for the L1 voter, so alpha means the same whatever the scale
        # of spend (on raw spend, alpha=0.01 shrinks almost nothing and the vote keeps nearly every column).
        y_l1 = y if self.task == "classification" else (y - y.mean()) / y.std()
        lasso_pipe = Pipeline([("scale", StandardScaler()), ("lasso", lasso)]).fit(X_filled, y_l1)
        coef = np.abs(np.ravel(lasso_pipe["lasso"].coef_))

        self.votes_ = ((importance > importance.mean()).astype(int)
                       + (mi > mi.mean())
                       + (coef > 1e-8))
        self.support_ = self.votes_ >= self.min_votes
        if not self.support_.any():  # never hand an empty table to the model
            self.support_ = self.votes_ == self.votes_.max()
        return self

    def _get_support_mask(self):
        return self.support_

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True  # so transform() lets NaN through too
        return tags


# Every builder takes (params, seed, task) and returns a selector (or "passthrough").
def _vote(p, seed, task):
    return VoteSelector(min_votes=p.get("min_votes", 2), task=task, random_state=seed)


def _rfe(p, seed, task):
    # RFE drops the column with the smallest |coefficient|, which is only comparable on scaled columns:
    # use it with `preprocessing.scaler: "standard"`.
    model = LogisticRegression(max_iter=2000) if task == "classification" else LinearRegression()
    return RFE(model, n_features_to_select=p.get("k", 30), step=p.get("step", 5))


_SELECTORS = {
    "passthrough": lambda p, seed, task: "passthrough",
    "vote": _vote,
    "rfe": _rfe,
}


def build_selector(cfg: dict, task: str = "classification"):
    """The selector named in `cfg["selection"]["type"]`, built with `selection.params` and the config seed."""
    selection = cfg["selection"]
    selector_type = selection["type"]
    if selector_type not in _SELECTORS:
        raise NotImplementedError(f"selector '{selector_type}' not implemented. Options: {list(_SELECTORS)}")
    return _SELECTORS[selector_type](selection.get("params") or {}, cfg["seed"], task)
