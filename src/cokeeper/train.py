"""Train the selected model and save it for the API and the demo.

By default it trains on everything before the last year, i.e. exactly the model behind the headline
number, so the demo can show rows the model has not seen.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from . import __version__
from .calibrate import CalibratedModel
from .models import MODELS
from .schema import DATE, LABEL
from .synth import DEFAULT_PATH, load_ledger

ARTIFACT = Path("artifacts/model.joblib")
RESULTS = Path("results/results.json")


def train(data: Path, results: Path, train_through: int | None = None) -> dict:
    df = load_ledger(data)
    years = df[DATE].dt.year
    train_through = train_through or int(years.max()) - 1
    df = df[years <= train_through]
    name = json.loads(results.read_text())["selected_model"]
    model = CalibratedModel(MODELS[name]).fit(df, df[LABEL])
    return {
        "model": model,
        "info": {
            "model": name,
            "version": __version__,
            "trained_through": train_through,
            "training_rows": len(df),
            "accounts": len(model.classes_),
            "training_data": "synthetic",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--train-through", type=int)
    parser.add_argument("--out", type=Path, default=ARTIFACT)
    args = parser.parse_args()
    bundle = train(args.data, args.results, args.train_through)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.out)
    print(bundle["info"], "->", args.out)


if __name__ == "__main__":
    main()
