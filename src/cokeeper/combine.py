"""Models built from other models: a lookup/model hybrid and an ensemble."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .models import AccountModel, BoostedTrees, Spec, recency_weights
from .schema import DATE
from .vendors import VendorHistory, merchant_keys

_REUSED: dict | None = None


@contextmanager
def reuse_fits():
    """Within one ledger, fit each (recipe, training rows) pair once. Only the study uses this."""
    global _REUSED
    _REUSED = {}
    try:
        yield
    finally:
        _REUSED = None


def fitted(recipe, df: pd.DataFrame, y, keep: bool = True) -> AccountModel:
    if _REUSED is None or not (keep or getattr(recipe, "cls", None) is BoostedTrees):
        return recipe().fit(df, y)
    key = (recipe, df.index.to_numpy().tobytes())
    if key not in _REUSED:
        _REUSED[key] = recipe().fit(df, y)
    return _REUSED[key]


def align(proba: np.ndarray, have: np.ndarray, want: np.ndarray) -> np.ndarray:
    """Reorder columns to `want`. Accounts the model does not know get probability 0."""
    out = np.zeros((len(proba), len(want)))
    out[:, np.searchsorted(want, have)] = proba
    return out


class LookupHybrid(AccountModel):
    """Trust the vendor's own history when it is long and consistent enough, else ask the model."""

    def __init__(
        self,
        base: Spec,
        min_rows: int = 2,
        min_share: float = 0.9,
        min_similarity: float = 0.6,
        history_half_life: float | None = None,
    ):
        self.base = base
        self.min_rows = min_rows
        self.min_share = min_share
        self.min_similarity = min_similarity
        self.history_half_life = history_half_life
        self.needs_date = base().needs_date

    def _fit(self, df, codes):
        half_life = self.history_half_life
        weights = recency_weights(df[DATE], half_life) if half_life else None
        self.history_ = VendorHistory(self.min_similarity).fit(
            merchant_keys(df), codes, len(self.classes_), weights
        )
        self.model_ = fitted(self.base, df, self.classes_[codes])

    def uses_lookup(self, df: pd.DataFrame) -> np.ndarray:
        rows, _ = self.history_.match(merchant_keys(df))
        counts = self.history_.counts_
        share = (counts.max(axis=1) / counts.sum(axis=1))[rows]
        enough = self.history_.rows_[rows] >= self.min_rows
        return (rows >= 0) & enough & (share >= self.min_share - 1e-9)

    def predict_proba(self, df):
        model = align(self.model_.predict_proba(df), self.model_.classes_, self.classes_)
        lookup = self.history_.account_mix(merchant_keys(df))[0]
        return np.where(self.uses_lookup(df)[:, None], lookup, model)


class Ensemble(AccountModel):
    """Weighted average of the members' probabilities.

    With `stack=True` the weights come from the training rows alone: members are fitted on the
    earliest 80%, the weights minimise log loss on the latest 20%, then members are refitted.
    """

    def __init__(self, members: tuple[Spec, ...], stack: bool = False):
        self.members = members
        self.stack = stack
        self.needs_date = any(m().needs_date for m in members)

    def _stack_weights(self, df, labels) -> np.ndarray:
        order = np.argsort(df[DATE].to_numpy(), kind="stable")
        cut = int(len(order) * 0.8)
        early, late = order[:cut], order[cut:]
        right = []
        for member in self.members:
            model = fitted(member, df.iloc[early], labels[early])
            proba = align(model.predict_proba(df.iloc[late]), model.classes_, self.classes_)
            codes = np.searchsorted(self.classes_, labels[late])
            right.append(proba[np.arange(len(late)), codes])
        right = np.column_stack(right)

        def loss(z):
            w = np.exp(z - z.max())
            return -np.log(np.clip(right @ (w / w.sum()), 1e-6, None)).mean()

        z = minimize(loss, np.zeros(len(self.members)), method="L-BFGS-B").x
        w = np.exp(z - z.max())
        return w / w.sum()

    def _fit(self, df, codes):
        labels = self.classes_[codes]
        n = len(self.members)
        self.weights_ = self._stack_weights(df, labels) if self.stack else np.full(n, 1 / n)
        self.models_ = [fitted(m, df, labels) for m in self.members]

    def predict_proba(self, df):
        return sum(
            w * align(m.predict_proba(df), m.classes_, self.classes_)
            for w, m in zip(self.weights_, self.models_, strict=True)
        )
