"""The accuracy study: new features stay on the training side and the rule is applied as written."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cokeeper import semantic, study
from cokeeper.base import active_rows, recency_weights, spec
from cokeeper.calibrate import CalibratedModel
from cokeeper.combine import Ensemble, LookupHybrid
from cokeeper.features import ExtraFeatures
from cokeeper.models import (
    BLEND,
    FINAL_MODEL,
    MODELS,
    BoostedTrees,
    EmbeddingNeighbours,
    LogisticEmbedding,
    LogisticText,
    NaiveBayes,
    row_text,
)
from cokeeper.schema import AMOUNT, DATE, FEATURE_COLUMNS, LABEL, MEMO, VENDOR
from cokeeper.study_report import END, START, brief, render, summary

ALL = ("amount", "day", "recurrence")
NB = spec(NaiveBayes)
NB_FULL = NB.but(half_life=1, retire_days=365, extra=ALL)
RECIPES = {
    "nb_full": NB_FULL,
    "lr_full": spec(LogisticText, half_life=1, retire_days=365, extra=ALL),
    "xgb_full": spec(BoostedTrees, half_life=1, retire_days=365, extra=("day", "recurrence")),
    "hybrid": spec(LookupHybrid, base=NB_FULL, history_half_life=1),
    "average": spec(Ensemble, members=(NB_FULL, spec(LogisticText))),
    "stack": spec(Ensemble, members=(NB_FULL, spec(LogisticText)), stack=True),
}
SEMANTIC = {
    "embedding_lr": spec(LogisticEmbedding),
    "neighbours": spec(EmbeddingNeighbours, k=5),
    "text_and_embedding": spec(LogisticText, embedding_weight=1.0),
}
needs_embeddings = pytest.mark.skipif(
    not semantic.available(), reason="embedding model not downloaded (run `make semantic`)"
)
EVERY = [
    *(pytest.param(r, id=n) for n, r in RECIPES.items()),
    *(pytest.param(r, id=n, marks=needs_embeddings) for n, r in SEMANTIC.items()),
]


def ledger_of(rows):
    df = pd.DataFrame(rows, columns=[DATE, VENDOR, AMOUNT])
    return df.assign(**{DATE: pd.to_datetime(df[DATE]), MEMO: ""})


# --- leakage ---------------------------------------------------------------------------------


@pytest.mark.parametrize("recipe", EVERY)
def test_predictions_use_declared_columns_and_not_other_test_rows(recipe, halves):
    train, test = halves
    model = recipe().fit(train, train[LABEL])
    assert set(model.columns) <= {*FEATURE_COLUMNS, DATE}
    visible = test[model.columns]
    batch = model.predict_proba(visible)
    np.testing.assert_allclose(batch.sum(axis=1), 1, atol=1e-5)
    single = np.vstack([model.predict_proba(visible.iloc[[i]]) for i in range(5)])
    np.testing.assert_allclose(batch[:5], single, atol=1e-6)


@pytest.mark.parametrize("recipe", [r for r in RECIPES.values()], ids=list(RECIPES))
def test_the_date_is_only_visible_to_models_that_declare_it(recipe, halves):
    train, test = halves
    model = recipe().fit(train, train[LABEL])
    if model.needs_date:
        with pytest.raises(KeyError):
            model.predict_proba(test[FEATURE_COLUMNS])
    else:
        model.predict_proba(test[FEATURE_COLUMNS])


def test_recurrence_ignores_the_same_day_and_the_future(halves):
    """Adding or changing later training rows must not move an earlier row's features."""
    train, _ = halves
    cut = train[DATE].sort_values().iloc[len(train) // 2]
    early = train[train[DATE] <= cut]
    past_only = train[train[DATE] < cut]

    def recurrence(history, rows):
        features = ExtraFeatures(("recurrence",))
        features._learn_history(history)
        return features.recurrence(rows)

    np.testing.assert_array_equal(recurrence(train, early), recurrence(early, early))
    today = train[train[DATE] == cut]
    np.testing.assert_array_equal(recurrence(train, today), recurrence(past_only, today))
    assert recurrence(train, early)[:, 0].max() > 3  # otherwise this test proves nothing


def test_recurrence_history_holds_training_rows_only(halves):
    train, test = halves
    model = NB_FULL().fit(train, train[LABEL])
    n_history = sum(len(days) for days, _ in model.extra_.history_.values())
    active = active_rows(train[DATE], train[LABEL].to_numpy(), 365)
    before = n_history
    model.predict_proba(test)
    after = sum(len(days) for days, _ in model.extra_.history_.values())
    assert before == after <= active.sum()


def test_recurrence_finds_a_monthly_vendor():
    monthly = [(f"2021-{m:02d}-05", "Tarnova Cloud", -20) for m in range(1, 13)]
    irregular = [(d, "Pellwick", -20) for d in ("2021-01-01", "2021-01-19", "2021-05-06")]
    irregular += [(d, "Pellwick", -20) for d in ("2021-07-22", "2021-11-08")]
    history = ledger_of(monthly + irregular)
    features = ExtraFeatures(("recurrence",))
    features.fit_transform(history)
    new = ledger_of(
        [("2022-01-05", "Tarnova Cloud", -21), ("2022-01-05", "Pellwick", -90)]
        + [("2022-01-05", "Nobody", -5), ("2021-01-05", "Tarnova Cloud", -20)]
    )
    assert features.tokens(new) == [
        "recurs_monthly steady_True",
        "recurs_irregular steady_False",
        "seen_never",
        "seen_never",  # its only same-day row is not strictly earlier
    ]


def test_extra_vocabulary_comes_from_training_rows_only(halves):
    train, test = halves
    model = NB.but(extra=("amount",))().fit(train, train[LABEL])
    odd = test.assign(**{AMOUNT: 9e8})
    token = "size_in_27"  # noqa: S105
    assert token in " ".join(model.extra_.tokens(odd))
    assert token not in model.extra_.vectorizer_.vocabulary_


@pytest.mark.parametrize("kinds", [("amount",), ("recurrence",), ALL])
@pytest.mark.parametrize("cls", [NaiveBayes, BoostedTrees])
def test_zero_amounts_do_not_crash_batch_scoring(cls, kinds, halves):
    """The API rejects zero, but a ledger scored in bulk can contain it, in training too."""
    train, test = (d.copy() for d in halves)
    train.iloc[::50, train.columns.get_loc(AMOUNT)] = 0.0
    test.iloc[::3, test.columns.get_loc(AMOUNT)] = [0.0, -0.0] * 50
    model = cls(extra=kinds).fit(train, train[LABEL])
    proba = model.predict_proba(test[model.columns])
    assert np.isfinite(proba).all()
    np.testing.assert_allclose(proba.sum(axis=1), 1, atol=1e-5)


def test_zero_amount_has_its_own_token():
    rows = ledger_of([("2022-01-05", "Quilliva", a) for a in (0, -0.0, -10, 10)])
    assert ExtraFeatures(("amount",)).tokens(rows) == [
        "size_zero",
        "size_zero",
        "sign_out size_out_3",
        "sign_in size_in_3",
    ]


def test_hybrid_history_and_stack_weights_never_see_test_rows(halves):
    train, test = halves
    hybrid = RECIPES["hybrid"]().fit(train, train[LABEL])
    assert hybrid.history_.rows_.sum() <= len(train)

    fitted_on = []

    class Spy(NaiveBayes):
        def _fit(self, df, codes):
            fitted_on.append(df)
            super()._fit(df, codes)

    Ensemble((spec(Spy), spec(Spy)), stack=True).fit(train, train[LABEL])
    probes, refits = fitted_on[:2], fitted_on[2:]
    assert all(len(p) == int(len(train) * 0.8) for p in probes)
    assert probes[0][DATE].max() <= train.drop(probes[0].index)[DATE].min()
    assert all(len(r) == len(train) for r in refits)
    assert not any(set(f.index) & set(test.index) for f in fitted_on)


@needs_embeddings
def test_embeddings_are_fixed_and_independent_of_the_batch(halves):
    train, test = halves
    texts = row_text(test)[:20]
    before = semantic.embed(texts).copy()
    LogisticEmbedding().fit(train, train[LABEL])
    semantic._VECTORS.clear()
    alone = np.vstack([semantic.embed([t]) for t in reversed(texts)])[::-1]
    np.testing.assert_array_equal(before, alone)


def test_missing_embedding_model_is_an_error_and_never_a_download(monkeypatch, tmp_path):
    monkeypatch.setattr(semantic, "CACHE", tmp_path)
    monkeypatch.setattr(semantic, "_VECTORS", {})
    monkeypatch.setattr(semantic.urllib.request, "urlopen", lambda *a, **k: pytest.fail("network"))
    semantic._runtime.cache_clear()
    with pytest.raises(semantic.SemanticModelMissing):
        semantic.embed(["tarnova fuel"])
    semantic._runtime.cache_clear()


# --- options ---------------------------------------------------------------------------------


def test_recency_weights_halve_and_average_one():
    dates = pd.Series(pd.to_datetime(["2020-01-01", "2021-01-01", "2022-01-01"]))
    w = recency_weights(dates, half_life=1)
    assert w.mean() == pytest.approx(1)
    assert w[1] / w[2] == pytest.approx(0.5, abs=0.01)


def test_accounts_out_of_use_are_retired():
    dates = pd.Series(pd.to_datetime(["2020-01-01", "2021-12-01", "2022-01-01"]))
    assert list(active_rows(dates, np.array(["old", "new", "new"]), 365)) == [False, True, True]


def test_hybrid_uses_the_lookup_only_when_history_is_long_and_consistent():
    rows = [("2021-01-01", "Tarnova Cafe", -5)] * 3 + [("2021-01-01", "Pellwick Fuel", -5)] * 4
    df = ledger_of([*rows, ("2021-01-01", "Quilliva", -5)])
    y = pd.Series(["a", "a", "a", "a", "a", "b", "b", "b"])
    model = LookupHybrid(NB, min_rows=2, min_share=0.9).fit(df, y)
    asked = ledger_of(
        [("2022-01-01", v, -5) for v in ("Tarnova Cafe", "Pellwick Fuel", "Quilliva", "Zzz")]
    )
    assert list(model.uses_lookup(asked)) == [True, False, False, False]
    base = NB().fit(df, y)
    np.testing.assert_allclose(model.predict_proba(asked)[1:], base.predict_proba(asked)[1:])


def test_calibration_accepts_every_new_recipe(halves):
    train, test = halves
    model = CalibratedModel(RECIPES["hybrid"]).fit(train, train[LABEL])
    confidence = model.confidence(model.predict_proba(test))
    assert ((confidence >= 0) & (confidence <= 1)).all()


# --- the rule --------------------------------------------------------------------------------


def candidate(name, mean, level, low=0.01):
    return {"name": name, "mean": mean, "gain": mean - 0.70, "level": level, "low": low}


def pick(*candidates):
    chosen = study.choose(list(candidates), lambda c: [c["low"], 1.0])
    return chosen and chosen["name"]


def test_rule_keeps_the_current_model_unless_the_gain_is_large_and_clear():
    assert pick(candidate("small", 0.709, 1)) is None
    assert pick(candidate("noisy", 0.75, 1, low=-0.001)) is None
    assert pick(candidate("good", 0.72, 5)) == "good"


def test_rule_prefers_the_simpler_of_close_candidates():
    leader = candidate("leader", 0.760, 5)
    assert pick(leader, candidate("close", 0.756, 3)) == "close"
    assert pick(leader, candidate("far", 0.754, 1)) == "leader"
    assert pick(leader, candidate("close", 0.756, 3), candidate("close2", 0.757, 3)) == "close2"


def test_exploration_never_scores_the_final_year(ledger, monkeypatch):
    s = study.Study(ledger, ledger["vendor_id"])
    monkeypatch.setattr(study, "BASES", {"Naive Bayes": study.NB})
    s.tune("x", study.feature_grid(study.NB)[:2])
    assert s.folds[s.final][0] == "2025"
    assert {i for _, i in s._predicted} == set(s.dev)
    assert all(len(row["years"]) == 3 for row in s.grid_rows)


def test_scrambling_the_final_year_changes_no_choice(ledger, monkeypatch):
    """Shuffle 2025's labels: the rule's choice, the final model's setting and every development
    score must stay the same. Naive Bayes gets its full published grids, the slow models small ones.
    """
    recency, features, hybrid = study.recency_grid, study.feature_grid, study.hybrid_grid
    monkeypatch.setattr(study, "BASES", {"Naive Bayes": study.NB, "Logistic regression": study.LR})
    monkeypatch.setattr(study, "recency_grid", lambda b: recency(b)[:: 1 if b == study.NB else 5])
    monkeypatch.setattr(study, "feature_grid", lambda b: features(b)[:: 1 if b == study.NB else 11])
    monkeypatch.setattr(study, "hybrid_grid", lambda b: hybrid(b)[::18])

    scrambled = ledger.copy()
    final_year = scrambled[DATE].dt.year == 2025
    shuffled = np.random.default_rng(0).permutation(scrambled.loc[final_year, LABEL])
    scrambled.loc[final_year, LABEL] = shuffled

    outcomes = []
    for data in (ledger, scrambled):
        s = study.Study(data, data["vendor_id"])
        with study.reuse_fits():
            finalists = s.explore(use_semantic=False)
            selected = study.apply_rule(s)
            cuts = [s.threshold(r) for r in (study.NB, finalists["Naive Bayes, combined"])]
        final_score = s.hits(finalists["Naive Bayes, combined"], s.final).mean()
        outcomes.append((finalists, selected, s.grid_rows, cuts, final_score))
    real, fake = outcomes
    assert real[:4] == fake[:4]
    assert real[1] != study.CURRENT  # a rule that never fires would pass trivially
    assert real[0]["Naive Bayes, combined"] == MODELS[FINAL_MODEL]
    assert real[4] > 0.7 and fake[4] < 0.2  # the scramble did reach the final year


def test_lowest_threshold_reaches_the_target_and_never_splits_ties():
    conf = np.array([0.9, 0.8, 0.8, 0.7])
    assert study.lowest_threshold(conf, np.array([True, True, False, False]), 0.95) == 0.9
    assert study.lowest_threshold(conf, np.array([True, True, True, False]), 0.95) == 0.8
    assert study.lowest_threshold(conf, np.zeros(4, bool), 0.95) is None
    assert not study.at_least(conf, None).any()
    assert list(study.at_least(conf, 0.8)) == [True, True, True, False]


def test_auto_post_uses_calibrated_confidence_and_a_development_cut_off(ledger):
    s = study.Study(ledger, ledger["vendor_id"])
    recipe = MODELS[FINAL_MODEL]
    report = s.auto_post(recipe)
    conf, ok = zip(*(s.confidence(recipe, i) for i in s.dev), strict=True)
    conf, ok = np.concatenate(conf), np.concatenate(ok)
    assert ok[conf >= report["threshold"]].mean() >= 0.95
    assert report["at_threshold_dev"]["share"] == (conf >= report["threshold"]).mean()

    _, train, test = s.folds[s.final]
    model = CalibratedModel(recipe).fit(train, train[LABEL])
    proba = model.predict_proba(test[FEATURE_COLUMNS])
    above = model.confidence(proba) >= report["threshold"]
    result = report["at_threshold_final"]
    assert result["share"] == above.mean()
    assert result["share_ci95"][0] < result["share"] < result["share_ci95"][1]
    assert result["accuracy_ci95"][0] < result["accuracy"] < result["accuracy_ci95"][1]

    same = s.auto_post(study.CURRENT)["at_threshold_final"]
    assert same["share_change"] == 0 and same["share_change_ci95"] == [0, 0]


# --- published results -----------------------------------------------------------------------


@pytest.fixture(scope="module")
def published():
    return json.loads(Path("results/experiments.json").read_text())


def test_named_models_are_the_ones_in_the_published_study(published):
    results = json.loads(Path("results/results.json").read_text())
    assert str(MODELS[results["rule_selected_model"]]) == published["selected"]["setting"]
    assert str(MODELS[results["final_model"]]) == published["final"]["setting"]
    assert results["final_model"] == FINAL_MODEL
    combined = next(f for f in published["finalists"] if f["name"] == "Naive Bayes, combined")
    assert combined["setting"] == published["final"]["setting"]


def test_final_model_is_never_presented_as_the_rule_s_choice(published):
    """The rule picked the blend. Publishing the final model without saying so would be false."""
    results = json.loads(Path("results/results.json").read_text())
    assert results["rule_selected_model"] == "blend" != results["final_model"]
    assert published["final"]["post_hoc"]
    readme = Path("README.md").read_text()
    assert "post-hoc choice of model, not a pre-registered result" in readme
    assert "did not select it" in Path("AUDIT.md").read_text()


def test_study_tables_are_the_generated_ones(published):
    assert Path("results/experiments.md").read_text() == render(published)
    for path, expected in (("AUDIT.md", summary(published)), ("README.md", brief(published))):
        assert Path(path).read_text().split(START)[1].split(END)[0].strip() == expected


@pytest.mark.parametrize("choice", ["selected", "final"])
def test_published_scores_recompute(choice, ledger, published):
    """Recompute both headline models' scores without the study's own scoring code."""
    setting = published[choice]["setting"]
    recipe = next(r for r in (BLEND, MODELS[FINAL_MODEL]) if str(r) == setting)
    row = next(f for f in published["finalists"] if f["setting"] == setting)
    years = ledger[DATE].dt.year
    for year, expected in zip(published["years"], row["accuracy"], strict=True):
        train, test = ledger[years < int(year)], ledger[years == int(year)]
        guess = recipe().fit(train, train[LABEL]).predict(test[FEATURE_COLUMNS])
        assert (guess == test[LABEL]).mean() == pytest.approx(expected, abs=0.005)


def test_removing_extras_reaches_every_level():
    assert "amount" in str(BLEND) and "amount" not in str(study.without_extras(BLEND))
