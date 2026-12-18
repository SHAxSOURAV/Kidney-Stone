"""Reproducible, leak-free training script for the Kidney-Stone dataset.

Fixes bugs present in the original notebook:
- Removes the broken StandardScaler-before-split / missing-scaler mismatch
  (Random Forest is scale-invariant, so it trains cleanly on raw features).
- Uses a stratified train/test split and 5-fold stratified cross-validation.
- Reports Accuracy, Precision, Recall, F1-score, ROC-AUC, and Confusion Matrix.
- Saves ``artifacts/model.joblib`` and ``artifacts/metrics.json``.

Usage:
    python -m src.train
    python -m src.train --data data/kidney-stone-dataset.csv --artifacts artifacts
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

from src.predict import ARTIFACTS_DIR, INPUT_COLUMNS, PROJECT_ROOT

DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "kidney-stone-dataset.csv"
TARGET_COLUMN = "Class"


def train(
    data_path: Path = DEFAULT_DATA_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
    n_estimators: int = 200,
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict:
    """Train, cross-validate, evaluate, and save the Random Forest classifier."""
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

    data_path = Path(data_path)
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    X = df[INPUT_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        class_weight="balanced",
    )

    # 5-fold stratified CV on training set only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=("accuracy", "f1", "roc_auc"),
    )

    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    feature_importances = {
        col: round(float(imp), 4)
        for col, imp in sorted(
            zip(INPUT_COLUMNS, model.feature_importances_),
            key=lambda item: item[1],
            reverse=True,
        )
    }

    metrics = {
        "model_type": "RandomForestClassifier",
        "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "cv_5fold": {
            "accuracy_mean": round(float(np.mean(cv_scores["test_accuracy"])), 4),
            "accuracy_std": round(float(np.std(cv_scores["test_accuracy"])), 4),
            "f1_mean": round(float(np.mean(cv_scores["test_f1"])), 4),
            "roc_auc_mean": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
        },
        "test": {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        },
        "feature_importances": feature_importances,
    }

    joblib.dump(model, artifacts_dir / "model.joblib")
    (artifacts_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Saved model.joblib and metrics.json to:", artifacts_dir)
    print(json.dumps(metrics, indent=2))
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Kidney-Stone Random Forest classifier.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to CSV dataset")
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS_DIR, help="Output artifacts directory")
    parser.add_argument("--n-estimators", type=int, default=200, help="Number of trees")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        data_path=args.data,
        artifacts_dir=args.artifacts,
        n_estimators=args.n_estimators,
    )
