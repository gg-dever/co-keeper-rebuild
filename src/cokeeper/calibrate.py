"""Calibrated confidence and review tiers.

A model's top probability is not the chance that it is right, least of all on next year's books.
We hold out the most recent slice of the training period, see how often the model was right there,
and fit a one-variable logistic (Platt) curve from raw confidence to P(correct). The model is then
refitted on the full training period. No test row is involved at any point.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .models import AccountModel
from .schema import DATE

GREEN = 0.90  # accept automatically
YELLOW = 0.60  # suggest, ask for a quick check; below this a person decides
TIERS = ("green", "yellow", "red")


def tier_of(confidence: np.ndarray) -> np.ndarray:
    return np.select([confidence >= GREEN, confidence >= YELLOW], ["green", "yellow"], "red")


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


class CalibratedModel:
    def __init__(self, factory: Callable[[], AccountModel], holdout: float = 0.2):
        self.factory = factory
        self.holdout = holdout

    def fit(self, df: pd.DataFrame, y: pd.Series) -> CalibratedModel:
        order = np.argsort(df[DATE].to_numpy(), kind="stable")
        cut = int(len(order) * (1 - self.holdout))
        early, late = order[:cut], order[cut:]
        probe = self.factory().fit(df.iloc[early], y.iloc[early])
        proba = probe.predict_proba(df.iloc[late])
        correct = probe.classes_[proba.argmax(axis=1)] == y.iloc[late].to_numpy()
        # With only one outcome there is no curve to fit: fall back to the observed rate.
        self.constant_ = float(correct.mean()) if correct.all() or not correct.any() else None
        if self.constant_ is None:
            self.curve_ = LogisticRegression(C=1e6).fit(_logit(proba.max(axis=1)), correct)
        self.model_ = self.factory().fit(df, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Uncalibrated class probabilities, used for ranking alternatives."""
        return self.model_.predict_proba(df)

    def confidence(self, proba: np.ndarray) -> np.ndarray:
        """Estimated probability that the top-ranked account is correct."""
        if self.constant_ is not None:
            return np.full(len(proba), self.constant_)
        return self.curve_.predict_proba(_logit(proba.max(axis=1)))[:, 1]
