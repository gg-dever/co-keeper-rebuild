"""Optional extra features: amount, day of month and recurrence.

Two forms of the same information: word-like tokens for the text models, numbers for the trees.

Recurrence asks whether this merchant tends to appear at monthly intervals and for a similar amount.
For every row, training or test, it looks only at training rows with a strictly earlier date, so a
row never sees itself, the future, or other test rows. It uses no labels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer

from .schema import AMOUNT, DATE
from .vendors import merchant_keys

KINDS = ("amount", "day", "recurrence")
MONTH = 30.44
GAP_TOLERANCE = 4  # days either side of a whole number of months
SIMILAR = np.log(1.2)  # within about 20% of the merchant's usual amount


def log_size(df: pd.DataFrame) -> np.ndarray:
    """Log of the absolute amount. Zero counts as one cent, since the log of 0 is infinite."""
    return np.log(np.maximum(np.abs(df[AMOUNT].to_numpy(dtype=float)), 0.01))


class ExtraFeatures:
    def __init__(self, kinds: tuple[str, ...]):
        if unknown := set(kinds) - set(KINDS):
            raise ValueError(f"unknown extra features: {sorted(unknown)}")
        self.kinds = kinds

    def _learn_history(self, df: pd.DataFrame) -> None:
        self.history_: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if "recurrence" not in self.kinds:
            return
        days = df[DATE].to_numpy().astype("datetime64[D]").astype(int)
        size = log_size(df)
        order = np.argsort(days, kind="stable")
        rows: dict[str, list[int]] = {}
        for i, key in zip(order, merchant_keys(df)[order], strict=True):
            if key:
                rows.setdefault(key, []).append(i)
        self.history_ = {k: (days[i], size[i]) for k, i in rows.items()}

    def recurrence(self, df: pd.DataFrame) -> np.ndarray:
        """Columns: earlier rows, median gap in days, share of monthly gaps, log amount ratio."""
        days = df[DATE].to_numpy().astype("datetime64[D]").astype(int)
        size = log_size(df)
        out = np.full((len(df), 4), np.nan)
        out[:, 0] = 0
        for i, key in enumerate(merchant_keys(df)):
            if key not in self.history_:
                continue
            seen, sizes = self.history_[key]
            n = int(np.searchsorted(seen, days[i], side="left"))  # strictly earlier rows
            if not n:
                continue
            out[i, 0] = n
            out[i, 3] = size[i] - np.median(sizes[:n])
            gaps = np.diff(np.unique(seen[:n]))
            if len(gaps):
                months = np.round(gaps / MONTH)
                near = np.abs(gaps - months * MONTH) <= GAP_TOLERANCE
                out[i, 1] = np.median(gaps)
                out[i, 2] = np.mean(near & (months >= 1))
        return out

    def numeric(self, df: pd.DataFrame) -> np.ndarray:
        blocks = [np.empty((len(df), 0))]
        if "amount" in self.kinds:
            amount = df[AMOUNT].to_numpy(dtype=float)
            blocks.append(np.column_stack([np.log1p(np.abs(amount)), np.sign(amount)]))
        if "day" in self.kinds:
            blocks.append(df[DATE].dt.day.to_numpy(dtype=float).reshape(-1, 1))
        if "recurrence" in self.kinds:
            blocks.append(self.recurrence(df))
        return np.hstack(blocks)

    def tokens(self, df: pd.DataFrame) -> list[str]:
        parts: list[list[str]] = [[] for _ in range(len(df))]
        if "amount" in self.kinds:
            for row, amount in zip(parts, df[AMOUNT].to_numpy(dtype=float), strict=True):
                if amount == 0:  # no direction and no order of magnitude
                    row.append("size_zero")
                    continue
                way = "in" if amount > 0 else "out"
                row += [f"sign_{way}", f"size_{way}_{round(3 * np.log10(abs(amount)))}"]
        if "day" in self.kinds:
            for row, day in zip(parts, df[DATE].dt.day, strict=True):
                row.append(f"day_{(day - 1) // 5}")
        if "recurrence" in self.kinds:
            for row, (n, gap, monthly, ratio) in zip(parts, self.recurrence(df), strict=True):
                if n < 4:
                    row.append("seen_never" if n == 0 else "seen_few")
                    continue
                regular = "monthly" if monthly >= 0.75 else "often" if gap <= 10 else "irregular"
                row += [f"recurs_{regular}", f"steady_{abs(ratio) <= SIMILAR}"]
        return [" ".join(row) for row in parts]

    def fit_numeric(self, df: pd.DataFrame) -> np.ndarray:
        self._learn_history(df)
        return self.numeric(df)

    def fit_transform(self, df: pd.DataFrame) -> csr_matrix:
        self._learn_history(df)
        self.vectorizer_ = CountVectorizer(
            tokenizer=str.split, token_pattern=None, lowercase=False, dtype=float
        )
        return self.vectorizer_.fit_transform(self.tokens(df))

    def transform(self, df: pd.DataFrame) -> csr_matrix:
        return self.vectorizer_.transform(self.tokens(df))
