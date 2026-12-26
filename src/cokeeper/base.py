"""What every model shares: the fit/predict interface, recipes, and use of training dates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .schema import DATE, FEATURE_COLUMNS


@dataclass(frozen=True)
class Spec:
    """A model class plus its options: callable like a factory, hashable and picklable."""

    cls: type
    options: tuple[tuple[str, object], ...] = ()

    def __call__(self) -> AccountModel:
        return self.cls(**dict(self.options))

    def but(self, **changes) -> Spec:
        return Spec(self.cls, tuple(sorted({**dict(self.options), **changes}.items())))

    def __str__(self) -> str:
        return f"{self.cls.__name__}({', '.join(f'{k}={_show(v)}' for k, v in self.options)})"


def _show(value) -> str:
    if isinstance(value, tuple):
        return "[" + ", ".join(_show(v) for v in value) + "]"
    return str(value)


def spec(cls: type, **options) -> Spec:
    return Spec(cls).but(**options)


def recency_weights(dates: pd.Series, half_life: float) -> np.ndarray:
    """Weight halves for every `half_life` years before the newest training row. Mean is 1."""
    age = (dates.max() - dates).dt.days.to_numpy() / 365.25
    weights = 0.5 ** (age / half_life)
    return weights / weights.mean()


def active_rows(dates: pd.Series, y: np.ndarray, days: int) -> np.ndarray:
    """Rows whose account was still in use in the last `days` days of the training period."""
    recent = (dates.max() - dates).dt.days.to_numpy() < days
    return np.isin(y, np.unique(y[recent]))


class AccountModel:
    classes_: np.ndarray
    half_life: float | None = None  # years; None weights every training row equally
    retire_days: int | None = None  # forget accounts unused for this long; None keeps all
    slow = False  # True if refitting is worth avoiding
    needs_date = False  # True if predictions read the transaction date
    _weights: np.ndarray | None = None

    def fit(self, df: pd.DataFrame, y: pd.Series) -> AccountModel:
        labels = np.asarray(y, dtype=str)
        if self.retire_days:
            keep = active_rows(df[DATE], labels, self.retire_days)
            df, labels = df[keep], labels[keep]
        self.classes_, codes = np.unique(labels, return_inverse=True)
        self._weights = recency_weights(df[DATE], self.half_life) if self.half_life else None
        self._fit(df, codes)
        self._weights = None
        return self

    @property
    def columns(self) -> list[str]:
        """What this model may read at prediction time."""
        return [*FEATURE_COLUMNS, DATE] if self.needs_date else FEATURE_COLUMNS

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(df).argmax(axis=1)]

    def _fit(self, df: pd.DataFrame, codes: np.ndarray) -> None:
        raise NotImplementedError

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError
