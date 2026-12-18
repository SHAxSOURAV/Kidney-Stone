"""Validation and inference helpers for the Kidney-Stone classifier.

Supports:
- Clean retrained model: ``artifacts/model.joblib`` (trained on raw features;
  no scaler mismatch).
- Legacy fallback: ``artifacts/model.pkl`` (originally trained on standardized
  data without saving the scaler — flagged with a warning in the UI).
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

INPUT_COLUMNS = [
    "Bp",
    "Sg",
    "Al",
    "Su",
    "Rbc",
    "Bu",
    "Sc",
    "Sod",
    "Pot",
    "Hemo",
    "Wbcc",
    "Rbcc",
    "Htn",
]

FEATURE_INFO: dict[str, dict[str, str]] = {
    "Bp": {"label": "Blood Pressure (mmHg)", "help": "Typical dataset range: 50–180 mmHg."},
    "Sg": {"label": "Specific Gravity", "help": "Urine specific gravity: 1.005–1.025."},
    "Al": {"label": "Albumin (0–5)", "help": "Urine albumin level on a 0–5 scale."},
    "Su": {"label": "Sugar (0–5)", "help": "Urine sugar level on a 0–5 scale."},
    "Rbc": {"label": "Red Blood Cells (Urine)", "help": "1 = Normal, 0 = Abnormal."},
    "Bu": {"label": "Blood Urea (mg/dL)", "help": "Typical dataset range: 1.5–391 mg/dL."},
    "Sc": {"label": "Serum Creatinine (mg/dL)", "help": "Typical dataset range: 0.4–76 mg/dL."},
    "Sod": {"label": "Sodium (mEq/L)", "help": "Typical dataset range: 4.5–163 mEq/L."},
    "Pot": {"label": "Potassium (mEq/L)", "help": "Typical dataset range: 2.5–47 mEq/L."},
    "Hemo": {"label": "Hemoglobin (g/dL)", "help": "Typical dataset range: 3.1–17.8 g/dL."},
    "Wbcc": {"label": "White Blood Cell Count (cells/cumm)", "help": "Typical dataset range: 2,200–26,400."},
    "Rbcc": {"label": "Red Blood Cell Count (millions/cmm)", "help": "Typical dataset range: 2.1–8.0."},
    "Htn": {"label": "Hypertension", "help": "1 = Yes, 0 = No."},
}


def get_risk_level(probability: float) -> str:
    """Map predicted positive-class probability in [0, 1] to a risk band."""
    if probability >= 0.65:
        return "High"
    if probability >= 0.35:
        return "Medium"
    return "Low"


def get_missing_columns(columns: list[str] | Any) -> list[str]:
    """Return required input columns missing from ``columns``."""
    col_set = set(columns)
    return [col for col in INPUT_COLUMNS if col not in col_set]


def load_bundle(artifacts_dir: Path = ARTIFACTS_DIR) -> dict[str, Any]:
    """Load the best available trained model and optional metrics metadata."""
    artifacts_dir = Path(artifacts_dir)
    metrics_path = artifacts_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None

    joblib_path = artifacts_dir / "model.joblib"
    if joblib_path.exists():
        import joblib

        return {
            "mode": "clean",
            "model": joblib.load(joblib_path),
            "metrics": metrics,
            "warning": None,
        }

    legacy_path = artifacts_dir / "model.pkl"
    if legacy_path.exists():
        with legacy_path.open("rb") as f:
            model = pickle.load(f)
        return {
            "mode": "legacy",
            "model": model,
            "metrics": metrics,
            "warning": (
                "Loaded legacy `artifacts/model.pkl`, which was originally trained on scaled data "
                "without saving its `StandardScaler`. Predictions on raw values may be inaccurate. "
                "Run `python -m src.train` to generate a clean `artifacts/model.joblib`."
            ),
        }

    raise FileNotFoundError(
        f"No model found in {artifacts_dir}. Run `python -m src.train` to train and save the model."
    )


def validate_dataframe(df: Any) -> Any:
    """Validate required columns and coerce numeric input values."""
    import pandas as pd

    missing = get_missing_columns(df.columns)
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")

    prepared = df[INPUT_COLUMNS].copy()
    for col in INPUT_COLUMNS:
        prepared[col] = pd.to_numeric(prepared[col], errors="coerce")
        if prepared[col].isna().any():
            bad_rows = prepared.index[prepared[col].isna()].tolist()[:5]
            raise ValueError(f"Column '{col}' has missing or non-numeric values (rows: {bad_rows}).")

    return prepared


def predict_batch(df: Any, bundle: dict[str, Any], threshold: float = 0.5) -> Any:
    """Run batch predictions for a DataFrame containing all required columns."""
    import numpy as np

    prepared = validate_dataframe(df)
    model = bundle["model"]

    # Pass DataFrame when model stores feature names; fallback to numpy array for legacy pickle.
    X = prepared if hasattr(model, "feature_names_in_") else prepared.to_numpy()
    if hasattr(model, "predict_proba"):
        probs = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    else:
        probs = np.asarray(model.predict(X), dtype=float)
    probs = np.clip(probs, 0.0, 1.0)

    results = df.copy()
    results["probability"] = np.round(probs, 4)
    results["probability_pct"] = np.round(probs * 100.0, 1)
    results["risk_level"] = [get_risk_level(float(p)) for p in probs]
    results["prediction"] = [
        "Positive (Class 1)" if float(p) >= threshold else "Negative (Class 0)" for p in probs
    ]
    return results


def predict_single(record: dict[str, Any], bundle: dict[str, Any], threshold: float = 0.5) -> dict[str, Any]:
    """Run prediction for a single patient record dict."""
    import pandas as pd

    row_df = pd.DataFrame([record])
    scored = predict_batch(row_df, bundle, threshold=threshold)
    prob = float(scored["probability"].iloc[0])

    return {
        "probability": prob,
        "percentage": prob * 100.0,
        "risk_level": str(scored["risk_level"].iloc[0]),
        "is_positive": prob >= threshold,
        "prediction": str(scored["prediction"].iloc[0]),
    }
