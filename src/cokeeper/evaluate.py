"""Run every experiment and write results/results.json and results/results.md.

Protocol, fixed before any score was seen:
* Year-based splits are the headline. The last year is the final test.
* The rule picks the learned model with the best mean accuracy on the earlier test years. The final
  year plays no part in that choice.
* Accounts that did not exist in training stay in the test set and count as errors.

The model we ship is FINAL_MODEL, which is not the rule's choice. It was adopted afterwards for the
reasons in AUDIT.md, section A5. Both are reported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .calibrate import GREEN, TIERS, YELLOW, CalibratedModel, tier_of
from .models import FINAL_MODEL, MODELS
from .report import render, update_readme
from .schema import FEATURE_COLUMNS, LABEL, VENDOR_ID
from .splits import Split, by_random, by_vendor, by_year
from .synth import DEFAULT_PATH, load_ledger

LEARNED = (
    "naive_bayes",
    "logistic_regression",
    "xgboost_no_vendor",
    "xgboost",
    "blend",
    "naive_bayes_combined",
)
STRONG_BASELINE = "vendor_lookup_matched"


def expected_calibration_error(confidence, correct, bins: int = 10) -> float:
    which = np.minimum((confidence * bins).astype(int), bins - 1)
    return float(
        sum(
            (which == b).mean() * abs(confidence[which == b].mean() - correct[which == b].mean())
            for b in np.unique(which)
        )
    )


def tier_table(confidence, correct) -> dict:
    tiers = tier_of(confidence)
    return {
        t: {
            "n": int((tiers == t).sum()),
            "share": float((tiers == t).mean()),
            "accuracy": float(correct[tiers == t].mean()) if (tiers == t).any() else None,
        }
        for t in TIERS
    }


def cluster_bootstrap(diff: np.ndarray, groups: np.ndarray, n_boot: int = 2000) -> list[float]:
    """95% interval for a mean, resampling whole vendors because their rows are not independent."""
    _, code = np.unique(groups, return_inverse=True)
    sums, sizes = np.bincount(code, weights=diff), np.bincount(code)
    draws = np.random.default_rng(0).integers(len(sums), size=(n_boot, len(sums)))
    means = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return [float(q) for q in np.quantile(means, [0.025, 0.975])]


def score_split(split: Split, models: dict) -> tuple[dict, dict[str, np.ndarray]]:
    name, train, test = split
    y = test[LABEL].to_numpy()
    features = test[FEATURE_COLUMNS]  # models never receive test labels, dates or vendor ids
    known = np.isin(y, train[LABEL].unique())
    out = {
        "split": name,
        "n_train": len(train),
        "n_test": len(test),
        "new_account_share": float(1 - known.mean()),
        "models": {},
    }
    hits = {}
    for model_name, factory in models.items():
        predicted = factory().fit(train, train[LABEL]).predict(features)
        hits[model_name] = predicted == y
        out["models"][model_name] = {
            "accuracy": float(hits[model_name].mean()),
            "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
        }
    return out, hits


def score_confidence(split: Split, factory) -> dict:
    _, train, test = split
    model = CalibratedModel(factory).fit(train, train[LABEL])
    proba = model.predict_proba(test[FEATURE_COLUMNS])
    correct = model.classes_[proba.argmax(axis=1)] == test[LABEL].to_numpy()
    confidence = model.confidence(proba)
    return {
        "accuracy": float(correct.mean()),
        "ece_raw": expected_calibration_error(proba.max(axis=1), correct),
        "ece_calibrated": expected_calibration_error(confidence, correct),
        "tiers": tier_table(confidence, correct),
    }


def select_model(year_folds: list[dict]) -> str:
    """The rule: best learned model on every year except the last."""
    development = year_folds[:-1]
    return max(
        LEARNED,
        key=lambda m: np.mean([fold["models"][m]["accuracy"] for fold in development]),
    )


def run(df: pd.DataFrame, groups: pd.Series, seeds: int = 5) -> dict:
    splits = {
        "year": list(by_year(df)),
        "random": list(by_random(df, seeds)),
        "vendor": list(by_vendor(df, groups, seeds)),
    }
    results: dict = {"splits": {}}
    hits = {}
    for kind, folds in splits.items():
        results["splits"][kind] = []
        for split in folds:
            fold, hits[kind, split[0]] = score_split(split, MODELS)
            results["splits"][kind].append(fold)
            print(kind, split[0], {m: round(s["accuracy"], 3) for m, s in fold["models"].items()})

    rule_choice = select_model(results["splits"]["year"])
    reported = tuple(dict.fromkeys((FINAL_MODEL, rule_choice)))
    results["rule_selected_model"] = rule_choice
    results["final_model"] = FINAL_MODEL
    for kind, folds in splits.items():
        for split, fold in zip(folds, results["splits"][kind], strict=True):
            fold["confidence"] = {m: score_confidence(split, MODELS[m]) for m in reported}

    name, train, test = splits["year"][-1]
    final = hits["year", name]
    test_groups = groups.loc[test.index].to_numpy()
    seen = np.isin(test_groups, groups.loc[train.index].unique())
    baseline = final[STRONG_BASELINE]
    results["final_year"] = {
        "year": name,
        "known_vendor_share": float(seen.mean()),
        "matched_lookup_known_vendors": float(baseline[seen].mean()),
        "matched_lookup_new_vendors": float(baseline[~seen].mean()),
        "models": {},
    }
    for m in reported:
        gain = final[m].astype(float) - baseline
        results["final_year"]["models"][m] = {
            "accuracy": float(final[m].mean()),
            "accuracy_ci95": cluster_bootstrap(final[m].astype(float), test_groups),
            "gain_over_matched_lookup": float(gain.mean()),
            "gain_ci95": cluster_bootstrap(gain, test_groups),
            "accuracy_known_vendors": float(final[m][seen].mean()),
            "accuracy_new_vendors": float(final[m][~seen].mean()),
        }
    results["thresholds"] = {"green": GREEN, "yellow": YELLOW}
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Co-Keeper on the synthetic ledger.")
    parser.add_argument("--data", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--readme", type=Path, help="also refresh the results block in this file")
    args = parser.parse_args()

    df = load_ledger(args.data)
    results = run(df, df[VENDOR_ID])
    results["data"] = {
        "rows": len(df),
        "accounts": int(df[LABEL].nunique()),
        "vendors": int(df[VENDOR_ID].nunique()),
        "largest_account_share": float(df[LABEL].value_counts(normalize=True).iloc[0]),
        "sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (args.out / "results.md").write_text(render(results))
    if args.readme:
        update_readme(args.readme, results)
    print(f"rule: {results['rule_selected_model']}, final: {results['final_model']}")


if __name__ == "__main__":
    main()
