import json

import pytest

from nafld.data import FEATURES, load_dataset
from nafld.predict import load_model, predict
from nafld.train import MODEL_DIR, best_f1_threshold, train

HEALTHY = {**dict.fromkeys(FEATURES, 0), "age": 45, "bmi": 25.0}


@pytest.fixture(scope="module")
def model():
    return load_model()


def test_best_f1_threshold_separates_classes():
    assert best_f1_threshold([0, 0, 1, 1], [0.1, 0.2, 0.7, 0.9]) == 0.7


def test_retraining_reproduces_saved_metrics():
    _, metrics = train(load_dataset())
    saved = json.loads((MODEL_DIR / "metrics.json").read_text())
    for name in ["roc_auc", "pr_auc", "brier"]:
        assert metrics["test"][name] == pytest.approx(saved["test"][name], abs=0.01)


def test_risk_rises_with_age_and_heart_failure(model):
    base = predict(model, HEALTHY).risk
    assert 0 < base < 1
    assert predict(model, {**HEALTHY, "age": 80}).risk > base
    assert predict(model, {**HEALTHY, "heart_failure": 1}).risk > base


def test_missing_bmi_is_allowed(model):
    assert 0 < predict(model, {**HEALTHY, "bmi": None}).risk < 1


def test_other_missing_features_are_rejected(model):
    with pytest.raises(ValueError, match="age"):
        predict(model, {**HEALTHY, "age": None})
