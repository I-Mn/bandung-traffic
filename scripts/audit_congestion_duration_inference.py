
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from congestion_duration_predictor import predict_remaining_duration

MODEL_FILE = ROOT / "models" / "congestion_duration_forecaster.joblib"
SOURCE_FILE = ROOT / "data" / "synthetic_traffic_multi_horizon_training.csv"
EPISODES_FILE = ROOT / "data" / "synthetic_congestion_episodes.csv"
DURATION_FILE = ROOT / "data" / "synthetic_congestion_duration_training.csv"


def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
    }


def main():

    print("=== INFERENCE PIPELINE AUDIT ===")

    model = joblib.load(MODEL_FILE)

    source = pd.read_csv(SOURCE_FILE)
    episodes = pd.read_csv(EPISODES_FILE)
    samples = pd.read_csv(DURATION_FILE)

    source["timestamp"] = pd.to_datetime(
        source["timestamp"], utc=True
    )

    episodes["start_time"] = pd.to_datetime(
        episodes["start_time"], utc=True
    )

    samples["timestamp"] = pd.to_datetime(
        samples["timestamp"], utc=True
    )

    # Reproduce the original chronological split.
    cutoff = source["timestamp"].quantile(0.80)

    test_episodes = episodes[
        episodes["start_time"] >= cutoff
    ]

    test_ids = set(test_episodes["episode_id"])

    test_samples = samples[
        samples["episode_id"].isin(test_ids)
    ].copy()

    test_samples = test_samples.sort_values(
        ["timestamp", "segment_id"]
    )

    # Prepare the same historical fields provided by
    # the real traffic collector.
    source["collected_at"] = source["timestamp"]
    source["speed_ratio"] = source["current_speed_ratio"]
    source["traffic_status"] = "success"
    source["weather_status"] = "success"

    histories = {
        road: group.sort_values("timestamp").reset_index(drop=True)
        for road, group in source.groupby("segment_id")
    }

    results = []
    failures = []

    print("Test episodes:", len(test_episodes))
    print("Test observations:", len(test_samples))
    print("Replaying inference using historical data...")

    for sample in test_samples.itertuples():

        road = sample.segment_id
        timestamp = sample.timestamp

        road_history = histories[road]

        # Only information available at the prediction
        # timestamp may be used.
        history = road_history[
            road_history["timestamp"] <= timestamp
        ].copy()

        try:
            result = predict_remaining_duration(
                history,
                road,
                model,
                now=timestamp + pd.Timedelta(minutes=1),
            )

            if result["status"] != "prediction":
                failures.append({
                    "episode_id": sample.episode_id,
                    "road": road,
                    "timestamp": timestamp,
                    "status": result["status"],
                    "message": result["message"],
                })
                continue

            actual = float(sample.remaining_duration_minutes)
            predicted = float(
                result["remaining_duration_minutes"]
            )

            results.append({
                "episode_id": sample.episode_id,
                "segment_id": road,
                "timestamp": timestamp,
                "elapsed_minutes": float(
                    sample.elapsed_congestion_minutes
                ),
                "actual_minutes": actual,
                "predicted_minutes": predicted,
                "absolute_error": abs(actual - predicted),
            })

        except Exception as error:
            failures.append({
                "episode_id": sample.episode_id,
                "road": road,
                "timestamp": timestamp,
                "status": "exception",
                "message": str(error),
            })

    result_df = pd.DataFrame(results)

    print("\n=== INFERENCE COMPLETION ===")
    print("Successful:", len(result_df))
    print("Failed:", len(failures))

    if result_df.empty:
        raise RuntimeError("No successful inference results.")

    # Overall metrics.
    metrics = calculate_metrics(
        result_df["actual_minutes"],
        result_df["predicted_minutes"],
    )

    print("\n=== WALK-FORWARD METRICS ===")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    # Episode-balanced evaluation.
    episode_metrics = (
        result_df.groupby("episode_id")["absolute_error"]
        .mean()
    )

    print("\n=== EPISODE-BALANCED MAE ===")
    print(f"{episode_metrics.mean():.4f} minutes")
    print("Evaluated episodes:", len(episode_metrics))

    # Per-road metrics.
    print("\n=== PER-ROAD RESULTS ===")

    for road, group in result_df.groupby("segment_id"):

        road_metrics = calculate_metrics(
            group["actual_minutes"],
            group["predicted_minutes"],
        )

        print(
            f"{road}: "
            f"MAE={road_metrics['MAE']:.2f} min, "
            f"RMSE={road_metrics['RMSE']:.2f} min, "
            f"observations={len(group)}, "
            f"episodes={group['episode_id'].nunique()}"
        )

    # Error by elapsed congestion duration.
    print("\n=== ERROR BY ELAPSED DURATION ===")

    result_df["elapsed_group"] = pd.cut(
        result_df["elapsed_minutes"],
        bins=[-1, 30, 90, 180, np.inf],
        labels=["0-30", "31-90", "91-180", "180+"],
    )

    for group_name, group in result_df.groupby(
        "elapsed_group", observed=True
    ):

        if group.empty:
            continue

        print(
            f"{group_name} min elapsed: "
            f"MAE={group['absolute_error'].mean():.2f} min, "
            f"n={len(group)}"
        )

    # Save audit output.
    output_file = (
        ROOT / "data" / "congestion_duration_inference_audit.csv"
    )

    result_df.to_csv(output_file, index=False)

    if failures:
        failure_file = (
            ROOT / "data" / "congestion_duration_inference_failures.csv"
        )

        pd.DataFrame(failures).to_csv(
            failure_file,
            index=False,
        )

        print("\nFailure details:", failure_file)

    print("\nAudit predictions saved:", output_file)
    print("\n=== AUDIT COMPLETED ===")


if __name__ == "__main__":
    main()
