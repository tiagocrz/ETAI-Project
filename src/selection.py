## FEATURE SELECTION - TODO ESTE FICHEIRO E FEATURE SELECTION (substitui o esqueleto antigo)
"""
Feature selection registry (the Pipeline's "select" step), built only from what was taught in
class (notebook 08): filters, wrapper, embedded and the combined VoteSelector.

The selector sits between "prep" and "model" in the Pipeline, so it is re-fitted on the TRAINING
rows of every CV fold: the validation rows never influence which columns are kept (no leakage).

config.yaml:
    selection:
      type: "vote"          # passthrough | vote | kbest_f | kbest_mi | rfe | from_model
      params: {min_votes: 2}
      search_spaces:        # (optional) keyed by selector type; tuned together with the model
        vote: {min_votes: {type: int, low: 1, high: 3}}
"""
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.feature_selection import (RFE, SelectFromModel, SelectKBest, SelectorMixin, f_classif,
                                       f_regression, mutual_info_classif, mutual_info_regression)
from sklearn.linear_model import Lasso, LogisticRegression, LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class VoteSelector(SelectorMixin, BaseEstimator):
    """
    Keeps the columns chosen by at least `min_votes` of three models, fitted on the training rows only:
      - a random forest votes for columns with ABOVE-AVERAGE importance;
      - gradient boosting votes for columns with ABOVE-AVERAGE importance;
      - an L1-penalised linear model votes for columns whose coefficient it does NOT shrink to 0.
    min_votes=1 keeps almost everything, 3 keeps only what all three agree on.

    `task` ("classification" / "regression") picks the matching models. The L1 voter standardises the
    columns itself (inside this selector), so the config can keep `scaler: "none"` and the L1 vote
    still compares columns fairly.
    """

    def __init__(self, min_votes: int = 2, task: str = "classification", random_state=None):
        self.min_votes = min_votes
        self.task = task
        self.random_state = random_state

    def fit(self, X, y):
        if self.task == "classification":
            forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=20,
                                            random_state=self.random_state, n_jobs=-1)
            booster = GradientBoostingClassifier(random_state=self.random_state)
            lasso = LogisticRegression(l1_ratio=1.0, C=0.01, solver="liblinear")
        else:
            forest = RandomForestRegressor(n_estimators=200, min_samples_leaf=20,
                                           random_state=self.random_state, n_jobs=-1)
            booster = GradientBoostingRegressor(random_state=self.random_state)
            lasso = Lasso(alpha=0.01, max_iter=10000)
        forest.fit(X, y)
        booster.fit(X, y)
        lasso_pipe = Pipeline([("scale", StandardScaler()), ("lasso", lasso)]).fit(X, y)
        coef = np.abs(np.ravel(lasso_pipe["lasso"].coef_))

        self.votes_ = ((forest.feature_importances_ > forest.feature_importances_.mean()).astype(int)
                       + (booster.feature_importances_ > booster.feature_importances_.mean())
                       + (coef > 1e-8))
        self.support_ = self.votes_ >= self.min_votes
        if self.support_.sum() == 0:  # never hand an empty table to the model
            self.support_ = self.votes_ == self.votes_.max()
        return self

    def _get_support_mask(self):
        return self.support_


# Every builder takes (params, seed, task) and returns a selector (or "passthrough").
def _vote(p, seed, task):
    return VoteSelector(min_votes=p.get("min_votes", 2), task=task, random_state=seed)


def _kbest_f(p, seed, task):
    return SelectKBest(f_classif if task == "classification" else f_regression, k=p.get("k", 30))


def _kbest_mi(p, seed, task):
    # mutual information is estimated with random neighbours: fix the seed through a partial
    from functools import partial
    func = mutual_info_classif if task == "classification" else mutual_info_regression
    return SelectKBest(partial(func, random_state=seed), k=p.get("k", 30))


def _rfe(p, seed, task):
    # RFE drops the column with the smallest |coefficient|: coefficients are only comparable on SCALED
    # columns, so use it with `preprocessing.scaler: "standard"` in config.yaml (as in class).
    model = LogisticRegression(max_iter=2000) if task == "classification" else LinearRegression()
    return RFE(model, n_features_to_select=p.get("k", 30), step=p.get("step", 5))


def _from_model(p, seed, task):
    forest = (RandomForestClassifier if task == "classification" else RandomForestRegressor)(
        n_estimators=200, min_samples_leaf=20, random_state=seed, n_jobs=-1)
    # threshold "mean" (default) keeps columns with above-average importance; "0.5*mean" is more permissive
    return SelectFromModel(forest, threshold=p.get("threshold", "mean"))


_SELECTORS = {
    "passthrough": lambda p, seed, task: "passthrough",
    "vote": _vote,
    "kbest_f": _kbest_f,
    "kbest_mi": _kbest_mi,
    "rfe": _rfe,
    "from_model": _from_model,
}


def build_selector(cfg: dict, task: str = "classification"):
    """The selector named in `cfg["selection"]["type"]`."""
    selection = cfg["selection"]
    selector_type = selection["type"]
    if selector_type not in _SELECTORS:
        raise NotImplementedError(f"selector '{selector_type}' not implemented. Options: {list(_SELECTORS)}")
    return _SELECTORS[selector_type](selection.get("params") or {}, cfg["seed"], task)
