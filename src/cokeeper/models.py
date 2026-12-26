"""Baselines and classifiers. Every model has fit(df, y), predict_proba(df) and classes_.

Options added by the accuracy study (recency, extra features, embeddings) are off by default, and
with them off each model behaves exactly as it did before the study.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline, make_union
from xgboost import XGBClassifier

from .features import ExtraFeatures
from .normalize import normalize_text
from .schema import AMOUNT, DATE, FEATURE_COLUMNS, MEMO, VENDOR
from .semantic import embed
from .vendors import VendorFeatures, VendorHistory, merchant_keys


def row_text(df: pd.DataFrame) -> list[str]:
    return [
        f"{normalize_text(v)} {normalize_text(m)}".strip()
        for v, m in zip(df[VENDOR], df[MEMO], strict=True)
    ]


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


class MajorityClass(AccountModel):
    def _fit(self, df, codes):
        self.prior_ = np.bincount(codes) / len(codes)

    def predict_proba(self, df):
        return np.tile(self.prior_, (len(df), 1))


class RawVendorLookup(AccountModel):
    """The payee's most common account, matching the payee field exactly (case-insensitive).

    Rows with no payee are grouped together, which gives them their own most common account.
    """

    def _fit(self, df, codes):
        self.prior_ = np.bincount(codes) / len(codes)
        names = df[VENDOR].str.strip().str.lower()
        table = pd.crosstab(names.to_numpy(), codes, normalize="index")
        self.table_ = {name: row for name, row in zip(table.index, table.to_numpy(), strict=True)}

    def predict_proba(self, df):
        names = df[VENDOR].str.strip().str.lower()
        return np.array([self.table_.get(n, self.prior_) for n in names]).reshape(len(df), -1)


class MatchedVendorLookup(AccountModel):
    """Same idea after normalization and fuzzy matching: a much stronger baseline."""

    def _fit(self, df, codes):
        self.history_ = VendorHistory().fit(merchant_keys(df), codes, len(self.classes_))

    def predict_proba(self, df):
        return self.history_.account_mix(merchant_keys(df))[0]


class _LinearText(AccountModel):
    """Shared by the two word models: text features, optional extra blocks, then a classifier."""

    def __init__(
        self,
        half_life: float | None = None,
        retire_days: int | None = None,
        extra: tuple[str, ...] = (),
        extra_weight: float = 1.0,
        embedding_weight: float = 0.0,
    ):
        self.half_life = half_life
        self.retire_days = retire_days
        self.extra = extra
        self.extra_weight = extra_weight
        self.embedding_weight = embedding_weight
        self.needs_date = bool({"day", "recurrence"} & set(extra))

    def _pipeline(self):
        raise NotImplementedError

    def _add_blocks(self, text, df, extra):
        blocks = [text]
        if self.extra:
            blocks.append(self.extra_weight * extra)
        if self.embedding_weight:
            blocks.append(csr_matrix(self.embedding_weight * embed(row_text(df))))
        return hstack(blocks, format="csr") if len(blocks) > 1 else text

    def _fit(self, df, codes):
        self.pipe_ = self._pipeline()
        text = self.pipe_[0].fit_transform(row_text(df))
        extra = None
        if self.extra:
            self.extra_ = ExtraFeatures(self.extra)
            extra = self.extra_.fit_transform(df)
        self.pipe_[-1].fit(self._add_blocks(text, df, extra), codes, sample_weight=self._weights)

    def predict_proba(self, df):
        extra = self.extra_.transform(df) if self.extra else None
        text = self.pipe_[0].transform(row_text(df))
        return self.pipe_[-1].predict_proba(self._add_blocks(text, df, extra))


class NaiveBayes(_LinearText):
    def _pipeline(self):
        return make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), MultinomialNB(alpha=0.05)
        )


class LogisticText(_LinearText):
    def _pipeline(self):
        return make_pipeline(
            make_union(
                TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2),
            ),
            LogisticRegression(C=10, max_iter=2000),
        )


class LogisticEmbedding(AccountModel):
    """Logistic regression on sentence embeddings alone."""

    def __init__(self, C: float = 10.0):
        self.C = C

    def _fit(self, df, codes):
        self.head_ = LogisticRegression(C=self.C, max_iter=2000).fit(embed(row_text(df)), codes)

    def predict_proba(self, df):
        return self.head_.predict_proba(embed(row_text(df)))


class EmbeddingNeighbours(AccountModel):
    """Vote of the k most similar training rows. The vote decays smoothly with cosine distance."""

    temperature = 0.1

    def __init__(self, k: int = 5):
        self.k = k

    def _fit(self, df, codes):
        self.vectors_, self.codes_ = embed(row_text(df)), codes

    def predict_proba(self, df):
        similarity = embed(row_text(df)) @ self.vectors_.T
        nearest = np.argsort(-similarity.round(5), axis=1, kind="stable")[:, : self.k]
        votes = np.exp((np.take_along_axis(similarity, nearest, 1) - 1) / self.temperature)
        out = np.zeros((len(df), len(self.classes_)))
        np.add.at(out, (np.arange(len(df))[:, None], self.codes_[nearest]), votes)
        return out / out.sum(axis=1, keepdims=True)


class BoostedTrees(AccountModel):
    """XGBoost on word TF-IDF, amount and (optionally) out-of-fold vendor history."""

    def __init__(
        self,
        vendor_features: bool = True,
        seed: int = 0,
        half_life: float | None = None,
        retire_days: int | None = None,
        extra: tuple[str, ...] = (),
    ):
        self.vendor_features = vendor_features
        self.seed = seed
        self.half_life = half_life
        self.retire_days = retire_days
        self.extra = extra
        self.needs_date = bool({"day", "recurrence"} & set(extra))

    @staticmethod
    def _amount(df):
        amount = df[AMOUNT].to_numpy(dtype=float)
        return np.column_stack([np.log1p(np.abs(amount)), np.sign(amount), amount % 1 == 0])

    def _fit(self, df, codes):
        self.tfidf_ = TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, max_features=500, sublinear_tf=True
        )
        blocks = [self.tfidf_.fit_transform(row_text(df)).toarray(), self._amount(df)]
        if self.vendor_features:
            self.vendors_ = VendorFeatures(seed=self.seed)
            blocks.append(self.vendors_.fit_transform(df, codes, len(self.classes_), self._weights))
        if self.extra:
            self.extra_ = ExtraFeatures(self.extra)
            blocks.append(self.extra_.fit_numeric(df))
        self.booster_ = XGBClassifier(
            n_estimators=150,
            learning_rate=0.1,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.5,
            tree_method="hist",
            random_state=self.seed,
            n_jobs=4,
        ).fit(np.hstack(blocks).astype(np.float32), codes, sample_weight=self._weights)

    def predict_proba(self, df):
        blocks = [self.tfidf_.transform(row_text(df)).toarray(), self._amount(df)]
        if self.vendor_features:
            blocks.append(self.vendors_.transform(df))
        if self.extra:
            blocks.append(self.extra_.numeric(df))
        return self.booster_.predict_proba(np.hstack(blocks).astype(np.float32))


MODELS: dict[str, Callable[[], AccountModel]] = {
    "majority": MajorityClass,
    "vendor_lookup": RawVendorLookup,
    "vendor_lookup_matched": MatchedVendorLookup,
    "naive_bayes": NaiveBayes,
    "logistic_regression": LogisticText,
    "xgboost_no_vendor": lambda: BoostedTrees(vendor_features=False),
    "xgboost": BoostedTrees,
}
