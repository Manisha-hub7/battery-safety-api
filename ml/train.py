"""Train and evaluate the battery safety classifier.

Usage:
    python -m ml.train                       # default: 20,000 samples -> models/
    python -m ml.train --n-samples 5000 --out-dir /tmp/models

Two models are compared on the same held-out test set:
    - Logistic Regression (simple, interpretable baseline)
    - Random Forest (non-linear, handles feature interactions)
The model with the best macro F1 is saved. Recall on CRITICAL is reported
separately because missing a dangerous event costs far more than a false alarm.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from ml.features import add_features
from ml.simulate import FEATURES, LABELS, generate

MODEL_VERSION = "1.0.0"
MODEL_FILE = "battery_model.joblib"
METRICS_FILE = "metrics.json"


def build_candidates(seed: int) -> dict[str, Pipeline]:
    feats = ("features", FunctionTransformer(add_features))
    return {
        "logistic_regression": Pipeline(
            [
                feats,
                ("scale", StandardScaler()),
                ("model", LogisticRegression(max_iter=2000, class_weight="balanced")),
            ]
        ),
        "random_forest": Pipeline(
            [
                feats,
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def evaluate(pipe: Pipeline, X_test, y_test) -> dict:
    pred = pipe.predict(X_test)
    return {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "macro_f1": round(f1_score(y_test, pred, average="macro"), 4),
        "critical_recall": round(recall_score(y_test, pred, labels=[2], average="macro"), 4),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=[0, 1, 2]).tolist(),
        "report": classification_report(
            y_test, pred, labels=[0, 1, 2], target_names=list(LABELS.values()), output_dict=True
        ),
    }


def train(
    n_samples: int = 20_000, seed: int = 42, out_dir: str | Path = "models", verbose: bool = True
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    data = generate(n_samples=n_samples, seed=seed)
    X, y = data[FEATURES], data["label"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)

    results = {}
    fitted = {}
    for name, pipe in build_candidates(seed).items():
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        results[name] = evaluate(pipe, X_test, y_test)
        if verbose:
            r = results[name]
            print(
                f"{name:20s} accuracy={r['accuracy']:.3f} "
                f"macro_f1={r['macro_f1']:.3f} critical_recall={r['critical_recall']:.3f}"
            )

    best = max(results, key=lambda k: results[k]["macro_f1"])

    metrics = {
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "selected_model": best,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "features": FEATURES,
        "labels": LABELS,
        "results": results,
    }

    joblib.dump(
        {
            "pipeline": fitted[best],
            "features": FEATURES,
            "labels": LABELS,
            "model_version": MODEL_VERSION,
            "selected_model": best,
            "test_metrics": {k: results[best][k] for k in ("accuracy", "macro_f1", "critical_recall")},
        },
        out / MODEL_FILE,
    )
    (out / METRICS_FILE).write_text(json.dumps(metrics, indent=2))

    if verbose:
        print(f"\nSelected: {best}")
        print(f"Confusion matrix (rows = true SAFE/WARNING/CRITICAL):\n{results[best]['confusion_matrix']}")
        print(f"Saved model to {out / MODEL_FILE}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the battery safety classifier.")
    parser.add_argument("--n-samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="models")
    args = parser.parse_args()
    train(n_samples=args.n_samples, seed=args.seed, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
