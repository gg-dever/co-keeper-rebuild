"""Accuracy study: score every option, choose by a rule fixed in advance, then report 2025 once.

The rule and the grids were written in AUDIT.md (section A1) before anything here was run. Choices
use only the development years, i.e. every test year except the last.

The model that is served is not the rule's choice. It was adopted afterwards, for the reasons in
AUDIT.md (section A5). `selected` below always means the rule's choice and `final` the served model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from . import semantic
from .base import Spec, spec
from .calibrate import GREEN, CalibratedModel
from .combine import Ensemble, LookupHybrid, fitted, reuse_fits
from .evaluate import cluster_bootstrap
from .models import (
    FINAL_MODEL,
    MODELS,
    BoostedTrees,
    EmbeddingNeighbours,
    LogisticEmbedding,
    LogisticText,
    NaiveBayes,
)
from .schema import AMOUNT, DATE, LABEL, VENDOR_ID
from .splits import by_vendor, by_year
from .study_report import brief, render, summary, update
from .synth import DEFAULT_PATH, load_ledger

NB, LR, XGB = spec(NaiveBayes), spec(LogisticText), spec(BoostedTrees)
BASES = {"Naive Bayes": NB, "Logistic regression": LR, "XGBoost": XGB}
CURRENT = NB
MIN_GAIN = 0.01  # an eligible candidate beats the current model by at least this much
CLOSE = 0.005  # a simpler candidate may be this far behind the leader
TARGET_PRECISION = 0.95


# --- grids -----------------------------------------------------------------------------------


def recency_grid(base: Spec) -> list[Spec]:
    if base == XGB:
        settings = [(None, 365), (2, None), (1, None)]
    else:
        settings = product((None, 4, 2, 1, 0.5), (None, 365))
    return [base.but(half_life=h, retire_days=r) for h, r in settings]


def feature_grid(base: Spec) -> list[Spec]:
    if base == XGB:
        return [base.but(extra=e) for e in (("day",), ("recurrence",), ("day", "recurrence"))]
    sets = (("amount",), ("day",), ("recurrence",), ("amount", "day", "recurrence"))
    return [base.but(extra=e, extra_weight=w) for e, w in product(sets, (0.25, 0.5, 1.0))]


SEMANTIC_GRIDS = {
    "LR on embeddings": [spec(LogisticEmbedding, C=c) for c in (1, 10, 100)],
    "LR on TF-IDF + embeddings": [LR.but(embedding_weight=w) for w in (0.5, 1.0, 2.0)],
    "Embedding neighbours": [spec(EmbeddingNeighbours, k=k) for k in (5, 15)],
}


def hybrid_grid(base: Spec) -> list[Spec]:
    settings = product((1, 2, 4), (0.7, 0.9, 1.0), (0.6, 0.85), (None, 1))
    return [
        spec(
            LookupHybrid,
            base=base,
            min_rows=m,
            min_share=t,
            min_similarity=s,
            history_half_life=h,
        )
        for m, t, s, h in settings
    ]


# --- the rule --------------------------------------------------------------------------------


def complexity(recipe: Spec) -> int:
    """1 NB, 2 LR, 3 averages of those, 4 anything with XGBoost, 5 anything with embeddings."""
    options = dict(recipe.options)
    if recipe.cls in (LogisticEmbedding, EmbeddingNeighbours) or options.get("embedding_weight"):
        return 5
    if recipe.cls is BoostedTrees:
        return 4
    if recipe.cls is Ensemble:
        return max(3, *(complexity(m) for m in options["members"]))
    if recipe.cls is LookupHybrid:
        return complexity(options["base"])
    return {NaiveBayes: 1, LogisticText: 2}[recipe.cls]


def choose(candidates: list[dict], interval) -> dict | None:
    """Apply the selection rule. `interval(candidate)` gives the paired development interval.

    Returns None if nothing is eligible, in which case the current model stays.
    """
    ranked = sorted(candidates, key=lambda c: -c["mean"])  # stable: ties keep grid order
    eligible: list[dict] = []
    for c in ranked:
        too_far = c["mean"] < ranked[0]["mean"] - CLOSE
        if c["gain"] < MIN_GAIN or (eligible and too_far):
            break
        if interval(c)[0] > 0:
            eligible.append(c)
    return min(eligible, key=lambda c: (c["level"], -c["mean"])) if eligible else None


# --- statistics ------------------------------------------------------------------------------


def yearly_mean_interval(diffs: list, groups: list, n_boot: int = 2000) -> list[float]:
    """95% interval for the mean of yearly means, resampling whole vendors across all years."""
    _, code = np.unique(np.concatenate(groups), return_inverse=True)
    n = code.max() + 1
    draws = np.random.default_rng(0).integers(n, size=(n_boot, n))
    means, start = [], 0
    for diff in diffs:
        c = code[start : start + len(diff)]
        start += len(diff)
        sums, sizes = np.bincount(c, diff, minlength=n), np.bincount(c, minlength=n)
        means.append(sums[draws].sum(axis=1) / sizes[draws].sum(axis=1))
    return [float(q) for q in np.quantile(np.mean(means, axis=0), [0.025, 0.975])]


def lowest_threshold(confidence: np.ndarray, correct: np.ndarray, target: float) -> float | None:
    """Lowest cut-off at which rows at or above it are at least `target` accurate."""
    order = np.argsort(-confidence, kind="stable")
    conf, precision = confidence[order], np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    last_of_value = np.append(conf[1:] != conf[:-1], True)  # never split tied rows
    good = np.flatnonzero(last_of_value & (precision >= target))
    return float(conf[good[-1]]) if len(good) else None


def at_least(confidence: np.ndarray, cut: float | None) -> np.ndarray:
    """Rows at or above the cut-off. None means no cut-off reached the target, so no rows."""
    return np.zeros(len(confidence), bool) if cut is None else confidence >= cut


def share_and_accuracy(mask: np.ndarray, correct: np.ndarray) -> dict:
    accuracy = float(correct[mask].mean()) if mask.any() else None
    return {"share": float(mask.mean()), "accuracy": accuracy}


# --- the study -------------------------------------------------------------------------------


class Study:
    def __init__(self, df: pd.DataFrame, groups: pd.Series):
        self.df, self.groups = df, groups
        self.folds = list(by_year(df))
        self.dev = range(len(self.folds) - 1)
        self.final = len(self.folds) - 1
        self._predicted: dict = {}
        self._confidence: dict = {}
        self.grid_rows: list[dict] = []
        self.candidates: list[dict] = []

    def predict(self, recipe: Spec, i: int) -> np.ndarray:
        if (recipe, i) not in self._predicted:
            _, train, test = self.folds[i]
            model = fitted(recipe, train, train[LABEL], keep=False)
            self._predicted[recipe, i] = model.predict(test[model.columns])
        return self._predicted[recipe, i]

    def hits(self, recipe: Spec, i: int) -> np.ndarray:
        return self.predict(recipe, i) == self.folds[i][2][LABEL].to_numpy()

    def dev_mean(self, recipe: Spec) -> float:
        return float(np.mean([self.hits(recipe, i).mean() for i in self.dev]))

    def dev_interval(self, recipe: Spec) -> list[float]:
        diffs = [self.hits(recipe, i).astype(float) - self.hits(CURRENT, i) for i in self.dev]
        return yearly_mean_interval(diffs, [self.test_groups(i) for i in self.dev])

    def test_groups(self, i: int) -> np.ndarray:
        return self.groups.loc[self.folds[i][2].index].to_numpy()

    def seen_vendor(self, i: int) -> np.ndarray:
        return np.isin(self.test_groups(i), self.groups.loc[self.folds[i][1].index].unique())

    def tune(self, family: str, grid: list[Spec]) -> Spec:
        """Score a grid on the development years and return the best setting."""
        for recipe in grid:
            row = {
                "family": family,
                "setting": str(recipe),
                "level": complexity(recipe),
                "years": [float(self.hits(recipe, i).mean()) for i in self.dev],
                "mean": self.dev_mean(recipe),
                "gain": self.dev_mean(recipe) - self.dev_mean(CURRENT),
            }
            self.grid_rows.append(row)
            self.candidates.append({**row, "recipe": recipe})
        best = max(grid, key=self.dev_mean)  # the first of equals
        print(f"{family}: {self.dev_mean(best):.4f} {best}", flush=True)
        return best

    def explore(self, use_semantic: bool) -> dict[str, Spec]:
        """Every family, development years only. Returns the finalists."""
        finalists = dict(BASES)
        for base in BASES.values():
            self.tune("Existing models", [base])
        parts: dict[str, list[Spec]] = {name: [] for name in BASES}
        for name, base in BASES.items():
            for family, grid in (("recency", recency_grid), ("extra features", feature_grid)):
                best = self.tune(f"{name} + {family}", grid(base))
                finalists[f"{name} + {family}"] = best
                parts[name].append(best)
        embedding_only = []
        if use_semantic:
            for family, grid in SEMANTIC_GRIDS.items():
                best = self.tune(family, grid)
                finalists[family] = best
                if best.cls is LogisticText:
                    parts["Logistic regression"].append(best)
                else:
                    embedding_only.append(best)
        members = []
        for name, base in BASES.items():
            combined = base
            for part in parts[name]:
                if self.dev_mean(part) > self.dev_mean(base):
                    combined = combined.but(**dict(part.options))
            members.append(self.tune(f"{name}, combined", [combined]))
            finalists[f"{name}, combined"] = combined
        if embedding_only:
            members.append(max(embedding_only, key=self.dev_mean))
        subsets = [c for n in range(2, len(members) + 1) for c in combinations(members, n)]
        average = self.tune("Average", [spec(Ensemble, members=s) for s in subsets])
        finalists["Average"] = average
        stack = spec(Ensemble, members=tuple(members), stack=True)
        finalists["Stack"] = self.tune("Stack", [stack])
        for name, base in {
            "Naive Bayes": NB,
            "Logistic regression": LR,
            "Average": average,
        }.items():
            family = f"Lookup hybrid on {name}"
            finalists[family] = self.tune(family, hybrid_grid(base))
        return finalists

    def confidence(self, recipe: Spec, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Calibrated confidence of each test row, and whether its prediction was right."""
        if (recipe, i) not in self._confidence:
            _, train, test = self.folds[i]
            model = CalibratedModel(recipe).fit(train, train[LABEL])
            proba = model.predict_proba(test[model.model_.columns])
            correct = model.classes_[proba.argmax(axis=1)] == test[LABEL].to_numpy()
            self._confidence[recipe, i] = model.confidence(proba), correct
        return self._confidence[recipe, i]

    def threshold(self, recipe: Spec) -> float | None:
        """The 95% cut-off on calibrated confidence. Development years only."""
        scored = [self.confidence(recipe, i) for i in self.dev]
        conf, ok = (np.concatenate(x) for x in zip(*scored, strict=True))
        return lowest_threshold(conf, ok, TARGET_PRECISION)

    def final_coverage(self, recipe: Spec, cut: float | None, baseline: np.ndarray) -> dict:
        """Final-year rows at or above a fixed cut-off, with vendor-clustered intervals.

        `baseline` marks the rows the current model accepts at its own cut-off.
        """
        conf, ok = self.confidence(recipe, self.final)
        above = at_least(conf, cut)
        groups = self.test_groups(self.final)
        change = above.astype(float) - baseline
        accuracy_ci = None
        if above.any():
            accuracy_ci = cluster_bootstrap(ok[above].astype(float), groups[above])
        return {
            **share_and_accuracy(above, ok),
            "share_ci95": cluster_bootstrap(above.astype(float), groups),
            "accuracy_ci95": accuracy_ci,
            "share_change": float(change.mean()),
            "share_change_ci95": cluster_bootstrap(change, groups),
        }

    def auto_post(self, recipe: Spec) -> dict:
        cut = self.threshold(recipe)
        scored = [self.confidence(recipe, i) for i in self.dev]
        dev_conf, dev_ok = (np.concatenate(x) for x in zip(*scored, strict=True))
        current, _ = self.confidence(CURRENT, self.final)
        current_cut = self.threshold(CURRENT)
        return {
            "green_dev": share_and_accuracy(dev_conf >= GREEN, dev_ok),
            "green_final": self.final_coverage(recipe, GREEN, current >= GREEN),
            "threshold": cut,
            "at_threshold_dev": share_and_accuracy(at_least(dev_conf, cut), dev_ok),
            "at_threshold_final": self.final_coverage(recipe, cut, at_least(current, current_cut)),
        }

    def report_on(self, name: str, recipe: Spec) -> dict:
        """Everything about one finalist, including the final year."""
        print("reporting:", name, flush=True)
        years = [*self.dev, self.final]
        truth = [self.folds[i][2][LABEL].to_numpy() for i in years]
        split = {}
        for period, folds in {"dev": self.dev, "final": [self.final]}.items():
            hits = np.concatenate([self.hits(recipe, i) for i in folds])
            seen = np.concatenate([self.seen_vendor(i) for i in folds])
            split[period] = {"known": float(hits[seen].mean()), "new": float(hits[~seen].mean())}
        held_out = []
        for _, train, test in by_vendor(self.df, self.groups):
            model = fitted(recipe, train, train[LABEL])
            held_out.append(float((model.predict(test[model.columns]) == test[LABEL]).mean()))
        gain = self.hits(recipe, self.final).astype(float) - self.hits(CURRENT, self.final)
        return {
            "name": name,
            "setting": str(recipe),
            "level": complexity(recipe),
            "accuracy": [float(self.hits(recipe, i).mean()) for i in years],
            "dev_mean": self.dev_mean(recipe),
            "macro_f1": [
                float(f1_score(t, self.predict(recipe, i), average="macro", zero_division=0))
                for t, i in zip(truth, years, strict=True)
            ],
            "vendors": split,
            "held_out_vendors": float(np.mean(held_out)),
            "dev_gain": self.dev_mean(recipe) - self.dev_mean(CURRENT),
            "dev_gain_ci95": self.dev_interval(recipe),
            "final_gain": float(gain.mean()),
            "final_gain_ci95": cluster_bootstrap(gain, self.test_groups(self.final)),
            "auto_post": self.auto_post(recipe),
        }

    def monthly_refits(self, recipe: Spec) -> list[float]:
        """Accuracy per test year if the model is retrained each month on all earlier rows."""
        out = []
        month = self.df[DATE].dt.to_period("M")
        for _, _, test in self.folds:
            hits = []
            for m in sorted(month[test.index].unique()):
                train, now = self.df[month < m], self.df[month == m]
                model = recipe().fit(train, train[LABEL])
                hits.append(model.predict(now[model.columns]) == now[LABEL].to_numpy())
            out.append(float(np.concatenate(hits).mean()))
        return out


def without_extras(recipe: Spec) -> Spec:
    """The same recipe with every extra feature removed, at any depth."""
    options = dict(recipe.options)
    changes = {}
    if options.get("extra"):
        changes["extra"] = ()
    if "base" in options:
        changes["base"] = without_extras(options["base"])
    if "members" in options:
        changes["members"] = tuple(without_extras(m) for m in options["members"])
    return recipe.but(**changes)


def simulator_check(df: pd.DataFrame, groups: pd.Series, models: dict[str, Spec]) -> list[dict]:
    """How much of the gain rests on the generator's tidy amounts? Run after the choice is made.

    The generator gives every vendor in an account nearly the same price level. Here each vendor's
    amounts are multiplied by one random factor (log-normal, sigma 1), which breaks that pattern but
    keeps each vendor's own prices consistent.
    """
    names, code = np.unique(groups.to_numpy(), return_inverse=True)
    factor = np.exp(np.random.default_rng(0).normal(0, 1, len(names)))[code]
    spread = df.assign(**{AMOUNT: df[AMOUNT] * factor})
    cases = [("Naive Bayes", df, CURRENT)]
    for name, recipe in models.items():
        cases += [
            (name, df, recipe),
            (f"{name}, prices spread out by vendor", spread, recipe),
            (f"{name}, amount not used", df, without_extras(recipe)),
        ]
    rows = []
    for name, data, recipe in cases:
        with reuse_fits():
            s = Study(data, groups)
            new = ~s.seen_vendor(s.final)
            rows.append(
                {
                    "name": name,
                    "dev_mean": s.dev_mean(recipe),
                    "final": float(s.hits(recipe, s.final).mean()),
                    "final_new_vendors": float(s.hits(recipe, s.final)[new].mean()),
                }
            )
    return rows


def apply_rule(study: Study) -> Spec:
    """The rule's choice, made before any final-year score of a new option exists."""
    chosen = choose(study.candidates, lambda c: study.dev_interval(c["recipe"]))
    assert all(i != study.final for _, i in study._predicted)  # noqa: S101
    return chosen["recipe"] if chosen else CURRENT


def run(df: pd.DataFrame, groups: pd.Series, use_semantic: bool, grids_only: bool = False) -> dict:
    study = Study(df, groups)
    with reuse_fits(), threadpool_limits(1, user_api="blas"):  # one thread: same bytes every run
        finalists = study.explore(use_semantic)
        out = {
            "years": [name for name, *_ in study.folds],
            "semantic": f"{semantic.MODEL}@{semantic.REVISION}" if use_semantic else None,
            "grids": study.grid_rows,
        }
        if grids_only:
            return out
        selected = apply_rule(study)
        final = MODELS[FINAL_MODEL]  # fixed in code, not computed here: see AUDIT.md, section A5
        leader = max(study.candidates, key=lambda c: c["mean"])
        named = {recipe: name for name, recipe in reversed(finalists.items())}
        for name, recipe in (("Rule's choice", selected), ("Final model", final)):
            if recipe not in named:
                finalists[name] = recipe
                named[recipe] = name
        out["leader"] = {k: leader[k] for k in ("family", "setting", "level", "mean")}
        out["leader"]["ci95"] = study.dev_interval(leader["recipe"])
        out["selected"] = {"name": named[selected], "setting": str(selected)}
        out["final"] = {"name": named[final], "setting": str(final), "post_hoc": final != selected}
        out["changed"] = selected != CURRENT
        out["finalists"] = [study.report_on(n, r) for n, r in finalists.items()]
        out["monthly_refits"] = {
            named[r]: study.monthly_refits(r) for r in dict.fromkeys((CURRENT, selected, final))
        }
    with threadpool_limits(1, user_api="blas"):
        models = {"Rule's choice": selected, "Final model": final}
        out["simulator_check"] = simulator_check(df, groups, models)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--audit", type=Path, help="also refresh the study block in this file")
    parser.add_argument("--readme", type=Path, help="also refresh the short block in this file")
    parser.add_argument("--skip-semantic", action="store_true", help="do not need the 90 MB model")
    parser.add_argument("--grids-only", action="store_true", help="stop before the finalists")
    args = parser.parse_args()
    if not args.skip_semantic and not semantic.available():
        parser.error("embedding model not found: run `make semantic`, or pass --skip-semantic")

    df = load_ledger(args.data)
    if not args.skip_semantic:
        semantic.load_vectors()
    results = run(df, df[VENDOR_ID], not args.skip_semantic, args.grids_only)
    if not args.skip_semantic:
        semantic.save_vectors()
    results["sha256"] = hashlib.sha256(args.data.read_bytes()).hexdigest()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "experiments.json").write_text(json.dumps(results, indent=2) + "\n")
    if not args.grids_only:
        (args.out / "experiments.md").write_text(render(results))
        if args.audit:
            update(args.audit, summary(results))
        if args.readme:
            update(args.readme, brief(results))
        print(f"rule: {results['selected']['setting']}")
        print(f"final: {results['final']['setting']}")


if __name__ == "__main__":
    main()
