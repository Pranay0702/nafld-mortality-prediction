"""Predict risk for one person and explain the prediction."""

from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from xgboost import DMatrix

from nafld.data import FEATURES
from nafld.train import MODEL_DIR


@dataclass
class Prediction:
    risk: float
    high_risk: bool
    contributions: pd.Series  # SHAP value per feature; positive raises the risk


def load_model(path: Path = MODEL_DIR / "model.joblib") -> dict:
    return joblib.load(path)


def predict(bundle: dict, person: dict) -> Prediction:
    """Predict the risk of death. BMI may be None; every other feature is required."""
    missing = [f for f in FEATURES if f not in person or (person[f] is None and f != "bmi")]
    if missing:
        raise ValueError(f"Missing features: {', '.join(missing)}")

    row = pd.DataFrame([person])[FEATURES].astype(float)
    pipeline = bundle["pipeline"]
    risk = float(pipeline.predict_proba(row)[0, 1])

    prepared = DMatrix(pipeline.named_steps["preprocess"].transform(row))
    booster = pipeline.named_steps["model"].get_booster()
    shap_values = booster.predict(prepared, pred_contribs=True)[0, :-1]  # last value is the base
    return Prediction(risk, risk >= bundle["threshold"], pd.Series(shap_values, index=FEATURES))
