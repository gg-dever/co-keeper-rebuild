import json
from pathlib import Path

import numpy as np

from cokeeper.calibrate import CalibratedModel, tier_of
from cokeeper.evaluate import cluster_bootstrap, expected_calibration_error, tier_table
from cokeeper.models import MODELS
from cokeeper.report import END, START, render, summary
from cokeeper.schema import DATE, LABEL
from cokeeper.synth import DEFAULT_PATH

RESULTS = Path("results/results.json")


def test_tier_boundaries():
    assert list(tier_of(np.array([0.9, 0.8999, 0.6, 0.5999]))) == [
        "green",
        "yellow",
        "yellow",
        "red",
    ]


def test_tier_table_counts_and_empty_tier():
    table = tier_table(np.array([0.95, 0.95, 0.1]), np.array([True, False, False]))
    assert table["green"] == {"n": 2, "share": 2 / 3, "accuracy": 0.5}
    assert table["yellow"]["accuracy"] is None


def test_calibration_error_extremes():
    right, wrong = np.ones(10, bool), np.zeros(10, bool)
    assert expected_calibration_error(np.ones(10), right) == 0
    assert expected_calibration_error(np.ones(10), wrong) == 1


def test_cluster_bootstrap_is_wider_than_row_bootstrap():
    values = np.repeat(np.random.default_rng(0).integers(0, 2, 30), 20).astype(float)
    clustered = cluster_bootstrap(values, np.repeat(np.arange(30), 20))
    by_row = cluster_bootstrap(values, np.arange(600))
    assert clustered[1] - clustered[0] > 2 * (by_row[1] - by_row[0])


def test_calibrated_confidence_is_a_probability_and_keeps_the_ranking(halves):
    train, test = halves
    model = CalibratedModel(MODELS["naive_bayes"]).fit(train, train[LABEL])
    proba = model.predict_proba(test)
    confidence = model.confidence(proba)
    assert ((confidence >= 0) & (confidence <= 1)).all()
    assert (np.diff(confidence[proba.max(axis=1).argsort()]) >= -1e-12).all()


def test_accuracy_in_results_matches_an_independent_recount(ledger):
    """Recompute one published number without using the evaluation module."""
    fold = json.loads(RESULTS.read_text())["splits"]["year"][-1]
    years = ledger[DATE].dt.year
    train, test = ledger[years < 2025], ledger[years == 2025]
    payee = lambda d: d["vendor_name"].str.strip().str.lower()  # noqa: E731
    named = train[payee(train) != ""]
    modal = named.groupby(payee(named))[LABEL].agg(lambda s: s.value_counts().sort_index().idxmax())
    guess = payee(test).map(modal).fillna(train[LABEL].value_counts().index[0])
    published = fold["models"]["vendor_lookup"]["accuracy"]
    assert abs((guess == test[LABEL]).mean() - published) < 0.005
    assert fold["n_test"] == len(test)


def test_published_numbers_are_the_generated_ones():
    import hashlib

    results = json.loads(RESULTS.read_text())
    assert results["data"]["sha256"] == hashlib.sha256(DEFAULT_PATH.read_bytes()).hexdigest()
    assert Path("results/results.md").read_text() == render(results)
    block = Path("README.md").read_text().split(START)[1].split(END)[0].strip()
    assert block == summary(results)
