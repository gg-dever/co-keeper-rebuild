"""Baselines and classifiers. Every model has fit(df, y), predict_proba(df) and classes_."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline, make_union
from xgboost import XGBClassifier

from .normalize import normalize_text
from .schema import AMOUNT, MEMO, VENDOR
from .vendors import VendorFeatures, VendorHistory, merchant_keys


def row_text(df: pd.DataFrame) -> list[str]:
    return [
        f"{normalize_text(v)} {normalize_text(m)}".strip()
        for v, m in zip(df[VENDOR], df[MEMO], strict=True)
    ]


class AccountModel:
    classes_: np.ndarray

    def fit(self, df: pd.DataFrame, y: pd.Series) -> AccountModel:
        self.classes_, codes = np.unique(np.asarray(y, dtype=str), return_inverse=True)
        self._fit(df, codes)
        return self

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


class NaiveBayes(AccountModel):
    def _fit(self, df, codes):
        self.pipe_ = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), MultinomialNB(alpha=0.05)
        ).fit(row_text(df), codes)

    def predict_proba(self, df):
        return self.pipe_.predict_proba(row_text(df))


class LogisticText(AccountModel):
    def _fit(self, df, codes):
        self.pipe_ = make_pipeline(
            make_union(
                TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2),
            ),
            LogisticRegression(C=10, max_iter=2000),
        ).fit(row_text(df), codes)

    def predict_proba(self, df):
        return self.pipe_.predict_proba(row_text(df))


class BoostedTrees(AccountModel):
    """XGBoost on word TF-IDF, amount and (optionally) out-of-fold vendor history."""

    def __init__(self, vendor_features: bool = True, seed: int = 0):
        self.vendor_features = vendor_features
        self.seed = seed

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
            blocks.append(self.vendors_.fit_transform(df, codes, len(self.classes_)))
        self.booster_ = XGBClassifier(
            n_estimators=150,
            learning_rate=0.1,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.5,
            tree_method="hist",
            random_state=self.seed,
            n_jobs=4,
        ).fit(np.hstack(blocks).astype(np.float32), codes)

    def predict_proba(self, df):
        blocks = [self.tfidf_.transform(row_text(df)).toarray(), self._amount(df)]
        if self.vendor_features:
            blocks.append(self.vendors_.transform(df))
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
