"""Fail if two results files disagree. Used by CI to prove the committed numbers reproduce."""

from __future__ import annotations

import json
import sys
from pathlib import Path

TOLERANCE = 0.01  # tree models can differ slightly between CPU types


def differences(a, b, where: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        return [d for k in a for d in differences(a[k], b[k], f"{where}/{k}")]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        pairs = enumerate(zip(a, b, strict=True))
        return [d for i, (x, y) in pairs for d in differences(x, y, f"{where}/{i}")]
    if isinstance(a, float) and isinstance(b, float):
        return [] if abs(a - b) <= TOLERANCE else [f"{where}: {a:.4f} vs {b:.4f}"]
    return [] if a == b else [f"{where}: {a} vs {b}"]


def headline_numbers(results: dict) -> dict:
    """Accuracy of every model on every fold, plus the choice of model and the data hash."""
    return {
        "sha256": results["data"]["sha256"],
        "selected_model": results["selected_model"],
        "accuracy": {
            kind: [{m: s["accuracy"] for m, s in fold["models"].items()} for fold in folds]
            for kind, folds in results["splits"].items()
        },
    }


def main() -> None:
    a, b = (headline_numbers(json.loads(Path(p).read_text())) for p in sys.argv[1:3])
    problems = differences(a, b)
    if problems:
        sys.exit("Results do not reproduce:\n" + "\n".join(problems))
    print(f"Results reproduce within {100 * TOLERANCE:.0f} point.")


if __name__ == "__main__":
    main()
