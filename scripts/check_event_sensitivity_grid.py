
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

    print("=== EVENT SENSITIVITY GRID TEST ===")

    model = joblib.load(MODEL_FILE)
    df = pd.read_csv(DATA_FILE)

    with open(EVAL_FILE, encoding="utf-8") as file:
        evaluation = json.load(file)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True
    )

    test_start = pd.to_datetime(
        evaluation["test_start"],
        utc=True
    )

    # Use only held-out test observations without events
    test = df[
        (df["timestamp"] >= test_start)
        & (df["event_nearby"] == 0)
    ].copy()

    if test.empty:
        raise ValueError("No suitable test observations.")

    sample = test.sample(
        n=min(500, len(test)),
        random_state=42
    )

    baseline = sample[FEATURES].copy()

    baseline["event_nearby"] = 0
    baseline["event_scale"] = 0
    baseline["event_distance_km"] = 15.0
    baseline["event_impact"] = 0.0

    baseline_predictions = model.predict(baseline)

    scenarios = []

    for scale in [1, 2, 3]:

        for distance in [1, 2, 5, 9]:

            event = baseline.copy()

            impact = (
                scale * np.exp(-distance / 4)
            )

            event["event_nearby"] = 1
            event["event_scale"] = scale
            event["event_distance_km"] = distance
            event["event_impact"] = impact

            predictions = model.predict(event)

            differences = (
                predictions - baseline_predictions
            )

            scenarios.append({
                "scale": scale,
                "distance_km": distance,
                "event_impact": round(impact, 4),

                "mean_speed_ratio": round(
                    predictions.mean(), 5
                ),

                "mean_change_pp": round(
                    differences.mean() * 100, 3
                ),

                "slower_percent": round(
                    (differences < -0.001).mean() * 100, 1
                ),

                "unchanged_percent": round(
                    (np.abs(differences) <= 0.001).mean() * 100, 1
                ),

                "faster_percent": round(
                    (differences > 0.001).mean() * 100, 1
                ),
            })

    print("\n=== EVENT SENSITIVITY BY ROAD ===")

    for segment in sorted(sample["segment_id"].unique()):

        mask = sample["segment_id"] == segment

        road_baseline = baseline.loc[mask]

        base_predictions = model.predict(road_baseline)

        print(f"\n{segment}")

        for scale, distance in [
            (1, 2),
            (2, 2),
            (3, 2),
            (3, 5),
        ]:

            scenario = road_baseline.copy()

            impact = scale * np.exp(-distance / 4)

            scenario["event_nearby"] = 1
            scenario["event_scale"] = scale
            scenario["event_distance_km"] = distance
            scenario["event_impact"] = impact

            predictions = model.predict(scenario)

            difference = (
                predictions - base_predictions
            ).mean() * 100

            print(
                f"Scale {scale}, distance {distance} km: "
                f"{difference:.3f} pp"
            )
    
    results = pd.DataFrame(scenarios)

    print("\nBaseline:")
    print(
        "Average predicted speed ratio:",
        round(baseline_predictions.mean(), 5)
    )

    print("\nScenario results:")
    print(results.to_string(index=False))

    output = BASE_DIR / "data" / "event_sensitivity_grid.csv"

    results.to_csv(output, index=False)

    print("\nSaved to:", output)
    print("\nTEST COMPLETED")
    


if __name__ == "__main__":
    main()
