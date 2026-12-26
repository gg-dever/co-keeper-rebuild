"""Export the final model and its worked example for the explainer site in `site/`.

Writes three files, all from synthetic data and all byte-for-byte repeatable on one machine:

* `site/public/model.json`: everything the browser needs to run the final model
* `site/src/data/web_export.json`: example rows, one worked example, generator settings and accuracy
  at each confidence threshold
* `site/tests/fixtures/parity.json`: inputs with this package's answers, to test the TypeScript port

Scores are not exported here. The site reads those from `results/*.json`.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from . import normalize
from .calibrate import GREEN, YELLOW, tier_of
from .models import MatchedVendorLookup, row_text
from .schema import AMOUNT, DATE, FEATURE_COLUMNS, LABEL, MEMO, VENDOR
from .synth import ACCOUNTS, DEFAULT_PATH, Config, load_ledger
from .train import RESULTS, train
from .vendors import merchant_keys

SITE = Path("site")
MODEL, EXPORT, FIXTURE = (
    Path("public/model.json"),
    Path("src/data/web_export.json"),
    Path("tests/fixtures/parity.json"),
)
DIGITS = 9  # log-probabilities; the summed error stays far below the 1e-6 parity tolerance
WALKTHROUGH = "T007347"  # blank payee, trailing city, and a vendor whose old account was retired
EXAMPLES_PER_TIER = 8

# Awkward inputs, so that the port is tested on more than the generator's tidy output.
EDGE_ROWS = [
    ("", "nothing the model has ever seen", -10.0),
    ("", "x", 1.0),
    ("", "", -58.2),
    ("Tarnova Fuel", "POS PURCHASE TARNOVA FUEL #112", -58.2),
    ("", "POS DEBIT SQ *TARNOVA FUEL #112 PELLBRIDGE OR", -58.2),
    ("  sq*tst* paypal *Frâskona Sérvice Station  ", "diesel diesel DIESEL", -61.0),
    ("ﬁlter ½ Co. Ltd", "call 555-123-4567 or (555) 123-4567", -12.5),
    ("WWW.UBBEKKA.COM", "12/05/2024 order 2024-12-05 restock dry bags", -640.0),
    ("Mirvusk Labs—Inc", "pro plan\tseat licence\nmonthly plan", -46.0),
    ("A\u001cB\u001dDiesel", "RECURRING\u001fRENT # \u001c42 unit 3 lease", -2350.0),
    ("REFUND REFUND - Brackivar School", "REFUND half day paddle", -420.0),
    ("東京 Taxi \U0001f695", "airport ride", -38.0),
    ("Cafe OR", "crew lunch at the inn or", -34.0),
    ("Kİosk ſtraße", "stall fee", 0.01),
    ("Guided tour", "guided tour guided tour guided tour", 1e9),
    ("", "service charge", -0.5),
    ("", "service charge", 0.0),
]


def _round(values) -> list[float]:
    return [round(float(v), DIGITS) for v in values]


def _sparse(counts: np.ndarray, log_prob: np.ndarray) -> list[list[float]]:
    """Per feature: account, log-probability, account, log-probability, ... where it was seen."""
    out = []
    for j in range(counts.shape[1]):
        seen = np.flatnonzero(counts[:, j])
        out.append([v for c in seen for v in (int(c), round(float(log_prob[c, j]), DIGITS))])
    return out


def model_payload(bundle: dict) -> dict:
    calibrated = bundle["model"]
    words = calibrated.model_
    tfidf, nb = words.pipe_[0], words.pipe_[-1]
    terms = tfidf.get_feature_names_out().tolist()
    extra_terms = words.extra_.vectorizer_.get_feature_names_out().tolist()
    n = len(terms)

    # idf is stored as document counts, which are smaller and exact
    rows = bundle["info"]["training_rows"]
    kept = rows - bundle["retired_rows"]
    documents = np.rint((1 + kept) / np.exp(tfidf.idf_ - 1) - 1).astype(int)
    if not np.allclose(np.log((1 + kept) / (1 + documents)) + 1, tfidf.idf_, atol=1e-12):
        raise RuntimeError("idf is not the smoothed form the site implements")

    # a term never seen with an account has the same probability as every other unseen term
    smoothed = nb.feature_count_ + nb.alpha
    unseen = np.log(nb.alpha) - np.log(smoothed.sum(axis=1))
    return {
        "info": bundle["info"],
        "normalize": {
            "prefix": normalize._PREFIX.pattern,
            "noise": [
                p.pattern
                for p in (
                    normalize._PHONE,
                    normalize._DATE,
                    normalize._WEB,
                    normalize._NUMBERED,
                    normalize._LEGAL,
                )
            ],
            "states": sorted(normalize._STATES),
        },
        "accounts": calibrated.classes_.tolist(),
        "prior": _round(nb.class_log_prior_),
        "unseen": _round(unseen),
        "text": {
            "documents": kept,
            "terms": terms,
            "document_counts": documents.tolist(),
            "log_prob": _sparse(nb.feature_count_[:, :n], nb.feature_log_prob_[:, :n]),
        },
        "extra": {
            "weight": words.extra_weight,
            "terms": extra_terms,
            "log_prob": _sparse(nb.feature_count_[:, n:], nb.feature_log_prob_[:, n:]),
        },
        "calibration": {
            "constant": calibrated.constant_,
            "slope": None
            if calibrated.constant_ is not None
            else float(calibrated.curve_.coef_[0, 0]),
            "intercept": None
            if calibrated.constant_ is not None
            else float(calibrated.curve_.intercept_[0]),
        },
        "tiers": {"green": GREEN, "yellow": YELLOW},
    }


def predictions(bundle: dict, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Account positions, best first, and calibrated confidence."""
    model = bundle["model"]
    proba = model.predict_proba(rows[FEATURE_COLUMNS])
    return (-proba).argsort(axis=1, kind="stable"), model.confidence(proba)


def fixture_payload(bundle: dict, unseen: pd.DataFrame) -> dict:
    edge = pd.DataFrame(EDGE_ROWS, columns=FEATURE_COLUMNS)

    def rows(df: pd.DataFrame) -> list[dict]:
        ranked, confidence = predictions(bundle, df)
        accounts = bundle["model"].classes_
        return [
            {
                "vendor_name": v,
                "memo": m,
                "amount": float(a),
                "text": text,
                "top3": [str(accounts[i]) for i in order[:3]],
                "confidence": float(c),
            }
            for v, m, a, text, order, c in zip(
                df[VENDOR], df[MEMO], df[AMOUNT], row_text(df), ranked, confidence, strict=True
            )
        ]

    ledger = rows(unseen)
    for row, actual in zip(ledger, unseen[LABEL], strict=True):
        row["actual"] = actual
    return {"ledger": ledger, "edge": rows(edge)}


def _example(row: pd.Series) -> dict:
    return {
        "id": row["txn_id"],
        "date": row[DATE].strftime("%Y-%m-%d"),
        "vendor_name": row[VENDOR],
        "memo": row[MEMO],
        "amount": float(row[AMOUNT]),
        "actual": row[LABEL],
    }


def walkthrough(row: pd.Series, train_rows: pd.DataFrame, half_life: float) -> dict:
    """What vendor matching finds for one row, and how old that vendor's history is."""
    lookup = MatchedVendorLookup().fit(train_rows, train_rows[LABEL])
    one = row.to_frame().T
    position, similarity = lookup.history_.match(merchant_keys(one))
    matched = {i: k for k, i in lookup.history_.index_.items()}[int(position[0])]
    history = train_rows[merchant_keys(train_rows) == matched]
    counts = Counter(zip(history[DATE].dt.year, history[LABEL], strict=True))
    newest = int(train_rows[DATE].dt.year.max())
    return {
        "row": _example(row),
        "match": {
            "key": str(merchant_keys(one)[0]),
            "matched": matched,
            "similarity": round(float(similarity[0]), 4),
            "minimum": lookup.history_.min_similarity,
            "lookup_answer": str(lookup.predict(one)[0]),
        },
        "history": [
            {"year": int(y), "account": a, "rows": n} for (y, a), n in sorted(counts.items())
        ],
        "recency": [
            {"age": newest - year, "year": year, "weight": 0.5 ** ((newest - year) / half_life)}
            for year in sorted(train_rows[DATE].dt.year.unique().tolist())
        ],
    }


def threshold_curve(bundle: dict, unseen: pd.DataFrame) -> list[dict]:
    ranked, confidence = predictions(bundle, unseen)
    correct = bundle["model"].classes_[ranked[:, 0]] == unseen[LABEL].to_numpy()
    out = []
    for threshold in [*np.arange(0, 0.90, 0.05), *np.arange(0.90, 0.9951, 0.005)]:
        threshold = round(float(threshold), 3)
        accepted = confidence >= threshold
        if accepted.any():
            out.append(
                {
                    "threshold": threshold,
                    "share": float(accepted.mean()),
                    "accuracy": float(correct[accepted].mean()),
                    "rows": int(accepted.sum()),
                }
            )
    return out


def export_payload(bundle: dict, train_rows: pd.DataFrame, unseen: pd.DataFrame) -> dict:
    _, confidence = predictions(bundle, unseen)
    tiers = tier_of(confidence)
    picked = pd.concat(
        unseen[tiers == tier].sample(EXAMPLES_PER_TIER, random_state=0)
        for tier in ("green", "yellow", "red")
    )
    words = bundle["model"].model_
    cfg = Config()
    chosen = unseen[unseen["txn_id"] == WALKTHROUGH].iloc[0]
    return {
        "examples": [_example(row) for _, row in picked.iterrows()],
        "walkthrough": walkthrough(chosen, train_rows, words.half_life),
        "curve": threshold_curve(bundle, unseen),
        "settings": {
            "half_life_years": words.half_life,
            "retire_days": words.retire_days,
            "retired_accounts": sorted(
                set(train_rows[LABEL]) - set(bundle["model"].classes_.tolist())
            ),
            "calibration_share": bundle["model"].holdout,
            "terms": len(words.pipe_[0].vocabulary_),
        },
        "simulator": {
            "first_year": cfg.first_year,
            "last_year": cfg.last_year,
            "vendor_churn": cfg.vendor_churn,
            "vendor_recode": cfg.vendor_recode,
            "label_noise": cfg.label_noise,
            "descriptive_name_share": cfg.descriptive_name_share,
            "payee_blank": cfg.p_vendor_blank,
            "payee_messy": cfg.p_vendor_messy,
            "memo_bank": cfg.p_memo_bank,
            "memo_note": cfg.p_memo_note,
            "account_changes": [
                {
                    "account": a.label,
                    "start": a.start or None,
                    "end": None if a.end == 9999 else a.end,
                }
                for a in ACCOUNTS
                if a.start or a.end != 9999
            ],
        },
    }


def export(data: Path = DEFAULT_PATH, results: Path = RESULTS) -> dict[Path, str]:
    """File contents by path relative to the site folder."""
    ledger = load_ledger(data)
    bundle = train(data, results)
    years = ledger[DATE].dt.year
    through = bundle["info"]["trained_through"]
    train_rows, unseen = ledger[years <= through], ledger[years == through + 1]
    bundle["retired_rows"] = int((~train_rows[LABEL].isin(bundle["model"].classes_)).sum())

    def compact(payload) -> str:
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"

    return {
        MODEL: compact(model_payload(bundle)),
        EXPORT: json.dumps(export_payload(bundle, train_rows, unseen), indent=1) + "\n",
        FIXTURE: compact(fixture_payload(bundle, unseen)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--site", type=Path, default=SITE)
    args = parser.parse_args()
    for name, text in export(args.data, args.results).items():
        path = args.site / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"{path}: {len(text.encode()) / 1000:.0f} kB")


if __name__ == "__main__":
    main()
