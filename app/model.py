"""Loads the trained model once and turns readings into predictions."""

from __future__ import annotations

import os
from pathlib import Path

import joblib
import pandas as pd

from app.schemas import BatteryReading, Prediction, SafetyLevel

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "battery_model.joblib"

ACTIONS = {
    SafetyLevel.SAFE: "Normal operation. Keep monitoring.",
    SafetyLevel.WARNING: "Reduce charge/discharge current and increase cooling. Inspect the cell.",
    SafetyLevel.CRITICAL: "Disconnect charger and load, activate cooling, and isolate the cell immediately.",
}


class BatteryModel:
    def __init__(self, path: str | Path | None = None):
        path = Path(path or os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH))
        if not path.exists():
            raise FileNotFoundError(
                f"Model file not found at {path}. Train it first with: python -m ml.train"
            )
        bundle = joblib.load(path)
        self.pipeline = bundle["pipeline"]
        self.features: list[str] = bundle["features"]
        self.labels: dict[int, str] = bundle["labels"]
        self.version: str = bundle["model_version"]
        self.selected_model: str = bundle["selected_model"]
        self.test_metrics: dict[str, float] = bundle["test_metrics"]

    def predict(self, readings: list[BatteryReading]) -> list[Prediction]:
        frame = pd.DataFrame([r.model_dump() for r in readings])[self.features]
        probs = self.pipeline.predict_proba(frame)
        classes = list(self.pipeline.classes_)

        results = []
        for row in probs:
            by_level = {
                SafetyLevel(self.labels[c]): round(float(p), 4) for c, p in zip(classes, row, strict=True)
            }
            level = max(by_level, key=by_level.get)
            results.append(
                Prediction(
                    safety_level=level,
                    confidence=by_level[level],
                    probabilities=by_level,
                    recommended_action=ACTIONS[level],
                )
            )
        return results
