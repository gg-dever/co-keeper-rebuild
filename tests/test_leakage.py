"""Proof that nothing from the test side reaches the models."""

import inspect

import numpy as np
import pandas as pd
import pytest

from cokeeper import evaluate
from cokeeper.calibrate import CalibratedModel
from cokeeper.models import MODELS, BoostedTrees, LogisticText, NaiveBayes, row_text
from cokeeper.schema import DATE, FEATURE_COLUMNS, LABEL, VENDOR_ID
from cokeeper.splits import by_random, by_vendor, by_year
from cokeeper.vendors import VendorFeatures, VendorHistory, merchant_keys


def test_year_splits_only_train_on_the_past(ledger):
    folds = list(by_year(ledger))
    assert [name for name, *_ in folds] == ["2022", "2023", "2024", "2025"]
    for _, train, test in folds:
        assert train[DATE].max() < test[DATE].min()


def test_vendor_splits_share_no_vendor(ledger):
    for _, train, test in by_vendor(ledger, ledger[VENDOR_ID]):
        assert not set(train[VENDOR_ID]) & set(test[VENDOR_ID])


def test_splits_are_disjoint_and_keep_every_row(ledger):
    folds = [*by_random(ledger), *by_vendor(ledger, ledger[VENDOR_ID])]
    for _, train, test in folds:
        assert not set(train.index) & set(test.index)
        assert len(train) + len(test) == len(ledger)


def test_labels_ids_and_dates_are_not_features():
    assert not {LABEL, VENDOR_ID, DATE, "txn_id"} & set(FEATURE_COLUMNS)


@pytest.mark.parametrize("name", MODELS)
def test_models_work_when_given_only_feature_columns(name, halves):
    """Any model that reached for the label or vendor id would raise a KeyError here.

    Training dates may set how much a training row counts. The date of a predicted row is hidden.
    """
    train, test = halves
    model = MODELS[name]().fit(train[[*FEATURE_COLUMNS, DATE]], train[LABEL])
    proba = model.predict_proba(test[FEATURE_COLUMNS])
    assert proba.shape == (len(test), len(model.classes_))
    np.testing.assert_allclose(proba.sum(axis=1), 1, atol=1e-5)


@pytest.mark.parametrize("name", MODELS)
def test_a_prediction_does_not_depend_on_other_test_rows(name, halves):
    """If anything were refitted at prediction time, batch and single-row output would differ."""
    train, test = halves
    model = MODELS[name]().fit(train, train[LABEL])
    batch = model.predict_proba(test)[:5]
    single = np.vstack([model.predict_proba(test.iloc[[i]]) for i in range(5)])
    np.testing.assert_allclose(batch, single, atol=1e-6)


def test_vocabularies_and_vendor_tables_hold_training_values_only(halves):
    train, test = halves
    train_words = {w for text in row_text(train) for w in text.split()}
    test_only = {w for text in row_text(test) for w in text.split()} - train_words
    assert test_only  # otherwise this test proves nothing

    trees = BoostedTrees().fit(train, train[LABEL])
    bayes = NaiveBayes().fit(train, train[LABEL])
    logistic = LogisticText().fit(train, train[LABEL])
    vocabularies = [
        trees.tfidf_.vocabulary_,
        bayes.pipe_[0].vocabulary_,
        logistic.pipe_[0].transformer_list[0][1].vocabulary_,
    ]
    for vocabulary in vocabularies:
        assert not test_only & {w for term in vocabulary for w in term.split()}
    assert set(trees.vendors_.history_.index_) <= set(merchant_keys(train))


def test_vendor_features_of_training_rows_exclude_their_own_label(halves):
    """Changing one row's label must not change that row's own vendor features."""
    train, _ = halves
    classes, codes = np.unique(train[LABEL], return_inverse=True)
    before = VendorFeatures().fit_transform(train, codes, len(classes))
    row = 10
    changed = codes.copy()
    changed[row] = (codes[row] + 1) % len(classes)
    after = VendorFeatures().fit_transform(train, changed, len(classes))
    np.testing.assert_array_equal(before[row], after[row])

    # the naive in-sample encoding fails the same check, so the check can detect the leak
    keys = merchant_keys(train)
    naive = [
        VendorHistory().fit(keys, c, len(classes)).account_mix(keys)[0] for c in (codes, changed)
    ]
    assert not np.array_equal(naive[0][row], naive[1][row])


def test_evaluation_hides_everything_but_features_from_the_model(halves):
    seen = []

    class Spy(MODELS["majority"]):
        def _fit(self, df, codes):
            seen.append(("fit", set(df.index)))
            super()._fit(df, codes)

        def predict_proba(self, df):
            seen.append(("predict", set(df.columns)))
            return super().predict_proba(df)

    train, test = halves
    evaluate.score_split(("x", train, test), {"spy": Spy})
    evaluate.score_confidence(("x", train, test), Spy)
    fits = [rows for step, rows in seen if step == "fit"]
    assert fits and all(rows <= set(train.index) for rows in fits)
    # the calibration probe predicts on held-out *training* rows; every other call is test rows
    test_calls = [cols for step, cols in seen if step == "predict" and LABEL not in cols]
    assert len(test_calls) == 2 and all(cols == set(FEATURE_COLUMNS) for cols in test_calls)


def test_calibration_curve_never_sees_the_probe_training_rows(halves):
    train, _ = halves
    calls = []

    class Spy(MODELS["naive_bayes"]):
        def _fit(self, df, codes):
            calls.append(df)
            super()._fit(df, codes)

        def predict_proba(self, df):
            calls.append(df)
            return super().predict_proba(df)

    CalibratedModel(Spy).fit(train, train[LABEL])
    probe_fit, held_out, final_fit = calls
    assert not set(probe_fit.index) & set(held_out.index)
    assert probe_fit[DATE].max() <= held_out[DATE].min()
    assert len(final_fit) == len(train)


def test_model_choice_ignores_the_final_year():
    def fold(**accuracy):
        rest = {m: {"accuracy": accuracy.get(m, 0.1)} for m in evaluate.LEARNED}
        return {"models": rest}

    folds = [fold(naive_bayes=0.9), fold(naive_bayes=0.9), fold(xgboost=1.0)]
    assert evaluate.select_model(folds) == "naive_bayes"


def test_shuffled_labels_destroy_the_signal(halves):
    """A model that still scored well on shuffled labels would have a side channel."""
    train, test = halves
    shuffled = pd.Series(
        np.random.default_rng(0).permutation(train[LABEL].to_numpy()), index=train.index
    )
    real = (LogisticText().fit(train, train[LABEL]).predict(test) == test[LABEL]).mean()
    fake = (LogisticText().fit(train, shuffled).predict(test) == test[LABEL]).mean()
    assert fake < 0.2 < real


def test_normalization_has_no_fitted_state():
    import cokeeper.normalize as module

    assert not [n for n, o in vars(module).items() if inspect.isclass(o) and hasattr(o, "fit")]
