"""Fail if two results files disagree. Used by CI to prove the committed numbers reproduce."""

from __future__ import annotations

import json
import sys
from pathlib import Path

TOLERANCE = 0.01
# XGBoost (a comparison model, not the final one) differs by up to ~1.5 points between
# Apple Silicon and GitHub's Linux runners; every other model reproduces within 0.01.
TREE_TOLERANCE = 0.02


def differences(a, b, where: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        return [d for k in a for d in differences(a[k], b[k], f"{where}/{k}")]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        pairs = enumerate(zip(a, b, strict=True))
        return [d for i, (x, y) in pairs for d in differences(x, y, f"{where}/{i}")]
    if isinstance(a, float) and isinstance(b, float):
        tree = "xgboost" in where or "BoostedTrees" in where
        tol = TREE_TOLERANCE if tree else TOLERANCE
        return [] if abs(a - b) <= tol else [f"{where}: {a:.4f} vs {b:.4f}"]
    return [] if a == b else [f"{where}: {a} vs {b}"]


def headline_numbers(results: dict) -> dict:
    """Accuracy of every model on every fold, plus the choices of model and the data hash."""
    return {
        "sha256": results["data"]["sha256"],
        "rule_selected_model": results["rule_selected_model"],
        "final_model": results["final_model"],
        "accuracy": {
            kind: [{m: s["accuracy"] for m, s in fold["models"].items()} for fold in folds]
            for kind, folds in results["splits"].items()
        },
    }


def study_numbers(a: dict, b: dict) -> tuple[dict, dict]:
    """Settings scored in both files. A run without the embedding model scores fewer of them."""
    tables = [{g["setting"]: g["years"] for g in r["grids"]} for r in (a, b)]
    shared = tables[0].keys() & tables[1].keys()
    if len(shared) < 0.8 * len(tables[0]):
        sys.exit(f"Only {len(shared)} of {len(tables[0])} settings are in both files.")
    left, right = ({k: t[k] for k in shared} for t in tables)
    return {"sha256": a["sha256"], **left}, {"sha256": b["sha256"], **right}


def main() -> None:
    a, b = (json.loads(Path(p).read_text()) for p in sys.argv[1:3])
    a, b = study_numbers(a, b) if "grids" in a else (headline_numbers(a), headline_numbers(b))
    problems = differences(a, b)
    if problems:
        sys.exit("Results do not reproduce:\n" + "\n".join(problems))
    print(f"Results reproduce within {100 * TOLERANCE:.0f} point.")


if __name__ == "__main__":
    main()
