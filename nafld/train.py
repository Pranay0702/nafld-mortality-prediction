"""Train the final model and save it with its test metrics.

Run from the project root:  python -m nafld.train
The model settings were chosen in nafld_mortality_analysis.ipynb.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from nafld.data import BINARY_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET, load_dataset

RANDOM_STATE = 42
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def build_pipeline() -> Pipeline:
    """Create the untrained preprocessing and XGBoost pipeline."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    return Pipeline([
        ("preprocess", ColumnTransformer([
            ("numeric", numeric, NUMERIC_FEATURES),
            ("binary", "passthrough", BINARY_FEATURES),
        ])),
        ("model", XGBClassifier(
            learning_rate=0.05,
            max_depth=3,
            n_estimators=200,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
        )),
    ])


def best_f1_threshold(y_true, y_proba) -> float:
    """Return the probability cut-off with the highest F1 score."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    precision, recall = precision[:-1], recall[:-1]
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[f1.argmax()])


def evaluate(y_true, y_proba, threshold: float) -> dict:
    """Score predicted probabilities, using the threshold for class metrics."""
    y_pred = np.asarray(y_proba) >= threshold
    scores = {
        "people": len(y_true),
        "deaths": int(np.sum(y_true)),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
        "brier": brier_score_loss(y_true, y_proba),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    return {name: round(float(v), 4) if isinstance(v, float) else v for name, v in scores.items()}


def evaluate_groups(X: pd.DataFrame, y: pd.Series, y_proba, threshold: float) -> dict:
    """Evaluate the model separately by sex and by age group."""
    groups = {
        "Female": X["male"] == 0,
        "Male": X["male"] == 1,
        "Under 50": X["age"] < 50,
        "50 to 69": X["age"].between(50, 69),
        "70 and over": X["age"] >= 70,
    }
    return {name: evaluate(y[mask], y_proba[mask.to_numpy()], threshold) for name, mask in groups.items()}


def train(dataset: pd.DataFrame) -> tuple[dict, dict]:
    """Train on 80% of the data and evaluate on the rest.

    Returns the model bundle used for predictions, and the test metrics.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        dataset[FEATURES], dataset[TARGET],
        test_size=0.2, random_state=RANDOM_STATE, stratify=dataset[TARGET],
    )
    pipeline = build_pipeline()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    out_of_fold = cross_val_predict(pipeline, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold = best_f1_threshold(y_train, out_of_fold)

    pipeline.fit(X_train, y_train)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    bundle = {"pipeline": pipeline, "threshold": threshold, "average_risk": float(y_train.mean())}
    metrics = {
        "threshold": round(threshold, 4),
        "test": evaluate(y_test, y_proba, threshold),
        "test_by_group": evaluate_groups(X_test, y_test, y_proba, threshold),
    }
    return bundle, metrics


def main() -> None:
    bundle, metrics = train(load_dataset())
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_DIR / "model.joblib")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
