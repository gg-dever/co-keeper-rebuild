"""Vendor matching and vendor -> account history, learned from training rows only."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold

from .normalize import merchant_key
from .schema import MEMO, VENDOR


def merchant_keys(df: pd.DataFrame) -> np.ndarray:
    return np.array(
        [merchant_key(v, m) for v, m in zip(df[VENDOR], df[MEMO], strict=True)], dtype=object
    )


class VendorHistory:
    """Matches a merchant key to a known one (exact, then fuzzy) and returns its account mix.

    Fuzzy matching is nearest neighbour on character n-grams, which tolerates the truncation, typos
    and trailing city names found in bank strings.
    """

    def __init__(self, min_similarity: float = 0.6, smoothing: float = 1.0):
        self.min_similarity = min_similarity
        self.smoothing = smoothing

    def fit(
        self,
        keys: np.ndarray,
        codes: np.ndarray,
        n_classes: int,
        weights: np.ndarray | None = None,
    ) -> VendorHistory:
        weights = np.ones(len(codes)) if weights is None else weights
        self.prior_ = np.bincount(codes, weights, minlength=n_classes) / weights.sum()
        known = sorted({k for k in keys if k})
        self.index_ = {k: i for i, k in enumerate(known)}
        self.counts_ = np.zeros((len(known), n_classes))
        self.rows_ = np.zeros(len(known), dtype=int)  # history size, whatever the weights
        for key, code, weight in zip(keys, codes, weights, strict=True):
            if key:
                self.counts_[self.index_[key], code] += weight
                self.rows_[self.index_[key]] += 1
        self.vectorizer_ = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        self.matrix_ = self.vectorizer_.fit_transform(known)
        return self

    def match(self, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (row in the history table or -1, similarity) for each key."""
        rows = np.array([self.index_.get(k, -1) for k in keys], dtype=int)
        similarity = (rows >= 0).astype(float)
        todo = np.flatnonzero((rows < 0) & (keys != ""))
        if len(todo):
            scores = (self.vectorizer_.transform(keys[todo]) @ self.matrix_.T).toarray()
            best = scores.argmax(axis=1)
            score = scores[np.arange(len(todo)), best]
            accepted = score >= self.min_similarity
            rows[todo[accepted]] = best[accepted]
            similarity[todo[accepted]] = score[accepted]
        return rows, similarity

    def account_mix(self, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Smoothed P(account | vendor), similarity and history size. Unmatched: prior."""
        rows, similarity = self.match(keys)
        counts = np.where(rows[:, None] >= 0, self.counts_[rows], 0.0)
        support = counts.sum(axis=1)
        mix = (counts + self.smoothing * self.prior_) / (support[:, None] + self.smoothing)
        return mix, similarity, support


class VendorFeatures:
    """Vendor history as model features.

    Training rows are encoded out-of-fold: if a row's own label fed its vendor feature, the model
    would learn to trust the feature far more than it deserves on new data.
    """

    def __init__(self, n_folds: int = 5, seed: int = 0):
        self.n_folds = n_folds
        self.seed = seed

    @staticmethod
    def _encode(history: VendorHistory, keys: np.ndarray) -> np.ndarray:
        mix, similarity, support = history.account_mix(keys)
        return np.column_stack([mix, similarity, np.log1p(support)])

    def fit_transform(
        self,
        df: pd.DataFrame,
        codes: np.ndarray,
        n_classes: int,
        weights: np.ndarray | None = None,
    ) -> np.ndarray:
        keys = merchant_keys(df)
        weights = np.ones(len(codes)) if weights is None else weights
        out = np.empty((len(df), n_classes + 2))
        folds = KFold(self.n_folds, shuffle=True, random_state=self.seed)
        for fit_rows, encode_rows in folds.split(keys):
            history = VendorHistory().fit(
                keys[fit_rows], codes[fit_rows], n_classes, weights[fit_rows]
            )
            out[encode_rows] = self._encode(history, keys[encode_rows])
        self.history_ = VendorHistory().fit(keys, codes, n_classes, weights)
        return out

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return self._encode(self.history_, merchant_keys(df))
