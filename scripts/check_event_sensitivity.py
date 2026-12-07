
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "synthetic_date_training.csv"
MODEL_FILE = BASE_DIR / "models" / "date_traffic_forecaster.joblib"
EVAL_FILE = BASE_DIR / "data" / "date_forecast_evaluation.json"

FEATURES = [
    "segment_id",
    "free_flow_speed",
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
    "is_national_holiday",
    "is_joint_leave",
    "is_pre_holiday",
    "is_post_holiday",
    "is_long_weekend",
    "temperature",
    "humidity",
    "precipitation",
    "rain_probability",
    "wind_speed",
    "event_nearby",
    "event_scale",
    "event_distance_km",
    "event_impact",
]


def main():

    print("=== EVENT SENSITIVITY TEST ===")

    model = joblib.load(MODEL_FILE)
    df = pd.read_csv(DATA_FILE)

    with open(EVAL_FILE, encoding="utf-8") as file:
        evaluation = json.load(file)

    # Use the held-out testing period only
    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True
    )

    test_start = pd.to_datetime(
        evaluation["test_start"],
        utc=True
    )

    test = df[
        (df["timestamp"] >= test_start)
        & (df["event_nearby"] == 0)
    ].copy()

    if test.empty:
        raise ValueError("No suitable test observations.")

    sample = test.sample(
        n=min(200, len(test)),
        random_state=42
    )

    # Scenario A: No nearby event
    normal = sample[FEATURES].copy()

    # Scenario B: Medium-sized event 2 km away
    event = normal.copy()

    event["event_nearby"] = 1
    event["event_scale"] = 2
    event["event_distance_km"] = 2.0

    event["event_impact"] = (
        2 * np.exp(-2.0 / 4.0)
    )

    # Compare identical conditions
    normal_predictions = model.predict(normal)
    event_predictions = model.predict(event)

    differences = (
        event_predictions - normal_predictions
    )

    print("\nObservations tested:", len(sample))

    print(
        "No-event average prediction:",
        round(normal_predictions.mean(), 5)
    )

    print(
        "Event average prediction:",
        round(event_predictions.mean(), 5)
    )

    print(
        "Average event effect:",
        round(differences.mean(), 5)
    )

    print(
        "Average change in percentage points:",
        round(differences.mean() * 100, 3)
    )

    print(
        "Road scenarios predicted to slow down:",
        f"{(differences < -0.001).mean() * 100:.1f}%"
    )

    print(
        "Road scenarios predicted to speed up:",
        f"{(differences > 0.001).mean() * 100:.1f}%"
    )

    print("\nTEST COMPLETED")


if __name__ == "__main__":
    main()
