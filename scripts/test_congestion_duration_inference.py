
from pathlib import Path
import sys

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from congestion_duration_predictor import (
    predict_remaining_duration,
)

MODEL_FILE = ROOT / "models" / "congestion_duration_forecaster.joblib"

REAL_FILE = ROOT / "data" / "traffic_snapshots.csv"

SYNTHETIC_FILE = (
    ROOT / "data" / "synthetic_traffic_multi_horizon_training.csv"
)

EPISODES_FILE = ROOT / "data" / "synthetic_congestion_episodes.csv"

DURATION_FILE = (
    ROOT / "data" / "synthetic_congestion_duration_training.csv"
)

SEGMENTS = [
    "djunjunan",
    "buahbatu",
    "setiabudi",
    "amir_machmud",
    "cibiru",
]


def test_real_traffic(model):

    print("\n=== TEST 1: REAL TRAFFIC SNAPSHOTS ===")

    history = pd.read_csv(REAL_FILE)

    history["collected_at"] = pd.to_datetime(
        history["collected_at"],
        utc=True,
    )

    latest_time = history["collected_at"].max()

    # Use a reference time one minute after the latest
    # snapshot so the test is not affected by execution delay.
    reference_time = latest_time + pd.Timedelta(minutes=1)

    successful = 0

    for segment in SEGMENTS:

        result = predict_remaining_duration(
            history,
            segment,
            model,
            now=reference_time,
        )

        print(f"\n{segment}:")
        print("Status:", result["status"])
        print("Message:", result["message"])

        if result["status"] == "no_congestion":
            successful += 1

        if result["status"] == "prediction":
            print(
                "Remaining duration:",
                result["remaining_duration_minutes"],
            )

    print(
        f"\nReal traffic status tests: "
        f"{successful}/{len(SEGMENTS)}"
    )


def test_synthetic_congestion(model):

    print("\n=== TEST 2: SYNTHETIC CONGESTION EPISODE ===")

    source = pd.read_csv(
        SYNTHETIC_FILE,
        parse_dates=["timestamp"],
    )

    episodes = pd.read_csv(EPISODES_FILE)

    duration = pd.read_csv(DURATION_FILE)

    source["timestamp"] = pd.to_datetime(
        source["timestamp"], utc=True
    )

    episodes["start_time"] = pd.to_datetime(
        episodes["start_time"], utc=True
    )

    duration["timestamp"] = pd.to_datetime(
        duration["timestamp"], utc=True
    )

    # Reproduce the chronological cutoff used during training.
    cutoff = source["timestamp"].quantile(0.80)

    test_episodes = episodes[
        episodes["start_time"] >= cutoff
    ]

    test_ids = set(test_episodes["episode_id"])

    candidates = duration[
        duration["episode_id"].isin(test_ids)
    ].copy()

    if candidates.empty:
        raise ValueError(
            "No held-out congestion observations found."
        )

    # Choose one sample with approximately 60 minutes
    # remaining. The episode itself remains unseen by training.
    candidates["distance"] = (
        candidates["remaining_duration_minutes"] - 60
    ).abs()

    sample = candidates.sort_values("distance").iloc[0]

    segment = sample["segment_id"]
    sample_time = sample["timestamp"]

    # Reconstruct traffic history available at prediction time.
    history = source[
        (source["segment_id"] == segment)
        & (source["timestamp"] <= sample_time)
    ].copy()

    history["collected_at"] = history["timestamp"]

    # These fields are present in the real collector but not
    # in the synthetic training source.
    history["traffic_status"] = "success"
    history["weather_status"] = "success"

    # Use the same speed-ratio values used for episode labels.
    history["speed_ratio"] = history["current_speed_ratio"]

    expected = float(
        sample["remaining_duration_minutes"]
    )

    result = predict_remaining_duration(
        history,
        segment,
        model,
        now=sample_time + pd.Timedelta(minutes=1),
    )

    print("\nSelected road:", segment)
    print("Selected time:", sample_time)
    print("Held-out episode:", sample["episode_id"])

    print("\nInference status:", result["status"])

    if result["status"] != "prediction":
        raise RuntimeError(
            f"Inference failed: {result['message']}"
        )

    predicted = result["remaining_duration_minutes"]

    print(
        f"Expected remaining duration: {expected:.2f} minutes"
    )

    print(
        f"Predicted remaining duration: {predicted:.2f} minutes"
    )

    print(
        f"Absolute error: {abs(expected - predicted):.2f} minutes"
    )

    print(
        "Elapsed congestion:",
        f"{result['elapsed_congestion_minutes']:.1f} minutes",
    )

    print(
        "Estimated recovery:",
        result["estimated_recovery_time"],
    )

    print("\nSynthetic inference test: PASSED")


def main():

    print("=== CONGESTION DURATION INFERENCE TEST ===")

    for path in [
        MODEL_FILE,
        REAL_FILE,
        SYNTHETIC_FILE,
        EPISODES_FILE,
        DURATION_FILE,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    model = joblib.load(MODEL_FILE)

    print("Model loaded successfully.")

    test_real_traffic(model)
    test_synthetic_congestion(model)

    print("\n=== ALL TESTS COMPLETED ===")


if __name__ == "__main__":
    main()
