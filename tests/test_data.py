import pandas as pd
import pytest

from nafld.data import BINARY_FEATURES, FEATURES, TARGET, build_dataset, load_dataset


@pytest.fixture
def participants():
    return pd.DataFrame({
        "id": [1, 2, 2],
        "age": [50, 60, 60],
        "male": [0, 1, 1],
        "bmi": [25.0, None, None],
        "status": [0, 1, 1],
    })


def test_duplicate_participants_are_removed(participants):
    events = pd.DataFrame({"id": [1], "days": [-5], "event": ["diabetes"]})
    assert build_dataset(participants, events).index.tolist() == [1, 2]


def test_diagnoses_after_study_entry_are_ignored(participants):
    events = pd.DataFrame({
        "id": [1, 1, 2],
        "days": [-10, 1, 0],
        "event": ["diabetes", "stroke", "MI"],
    })
    dataset = build_dataset(participants, events)
    assert dataset.loc[1, "diabetes"] == 1
    assert dataset.loc[1, "stroke"] == 0  # diagnosed one day after entry
    assert dataset.loc[2, "heart_attack"] == 1  # diagnosed on the day of entry


def test_real_dataset():
    dataset = load_dataset()
    assert len(dataset) == 17_549
    assert dataset.index.is_unique
    assert dataset.columns.tolist() == FEATURES + [TARGET]
    assert "futime" not in dataset  # only known after the outcome
    assert dataset[BINARY_FEATURES + [TARGET]].isin([0, 1]).all().all()
