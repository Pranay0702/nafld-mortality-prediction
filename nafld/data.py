"""Load the study data and build features known at study entry."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Diagnosis code in medical_events.csv -> feature name
EVENT_FEATURES = {
    "nafld": "nafld_case",
    "MI": "heart_attack",
    "afib": "atrial_fibrillation",
    "ang/isc": "angina_ischemia",
    "cardiac arrest": "cardiac_arrest",
    "diabetes": "diabetes",
    "dyslipidemia": "dyslipidemia",
    "heart failure": "heart_failure",
    "htn": "hypertension",
    "stroke": "stroke",
}
NUMERIC_FEATURES = ["age", "bmi"]
BINARY_FEATURES = ["male", *EVENT_FEATURES.values()]
FEATURES = NUMERIC_FEATURES + BINARY_FEATURES
TARGET = "status"


def build_dataset(participants: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Return one row per participant with the model features and target.

    Diagnoses made after study entry (days > 0) are ignored, because using
    them would leak information from the future into the model.
    """
    people = participants.drop_duplicates(subset="id").set_index("id")
    known = events[(events["days"] <= 0) & events["id"].isin(people.index)]

    dataset = people[["age", "bmi", "male"]].copy()
    for code, feature in EVENT_FEATURES.items():
        diagnosed = known.loc[known["event"] == code, "id"]
        dataset[feature] = dataset.index.isin(diagnosed).astype(int)
    dataset[TARGET] = people[TARGET]
    return dataset[FEATURES + [TARGET]]


def load_dataset(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Read the raw CSV files and build the modelling dataset."""
    participants = pd.read_csv(data_dir / "participants.csv")
    events = pd.read_csv(data_dir / "medical_events.csv")
    return build_dataset(participants, events)
