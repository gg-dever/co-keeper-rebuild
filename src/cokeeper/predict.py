"""One prediction path shared by the API and the demo."""

from __future__ import annotations

import pandas as pd

from .calibrate import CalibratedModel, tier_of
from .schema import FEATURE_COLUMNS


def predict_rows(model: CalibratedModel, rows: pd.DataFrame, alternatives: int = 3) -> list[dict]:
    proba = model.predict_proba(rows[FEATURE_COLUMNS])
    confidence = model.confidence(proba)
    ranked = (-proba).argsort(axis=1, kind="stable")[:, :alternatives]
    return [
        {
            "account": str(model.classes_[order[0]]),
            "confidence": round(float(c), 4),
            "tier": str(tier),
            "alternatives": [str(model.classes_[i]) for i in order[1:]],
        }
        for order, c, tier in zip(ranked, confidence, tier_of(confidence), strict=True)
    ]
