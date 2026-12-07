
from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "synthetic_traffic_multi_horizon_training.csv"
OUTPUT_FILE = ROOT / "data" / "synthetic_congestion_duration_training.csv"
EPISODES_FILE = ROOT / "data" / "synthetic_congestion_episodes.csv"
METADATA_FILE = ROOT / "data" / "synthetic_congestion_duration_metadata.json"

# Experimental episode definitions
START_THRESHOLD = 0.80
RECOVERY_THRESHOLD = 0.85
MAX_GAP_MINUTES = 20

FEATURES = [
    "segment_id",
    "current_speed_ratio",
    "current_speed",
    "free_flow_speed",
    "elapsed_congestion_minutes",
    "speed_ratio_change_15m",
    "speed_ratio_change_30m",
    "has_15m_history",
    "has_30m_history",
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "is_weekend",
    "temperature",
    "humidity",
    "precipitation",
    "wind_speed",
]

TARGET = "remaining_duration_minutes"


def prepare_features(df):
    """Create features that are available at prediction time."""

    result = []

    for _, group in df.groupby("segment_id", sort=False):

        group = group.sort_values("timestamp").copy()

        time_diff = group["timestamp"].diff().dt.total_seconds() / 60

        previous_ratio = group["current_speed_ratio"].shift(1)
        previous_2_ratio = group["current_speed_ratio"].shift(2)

        previous_2_time = group["timestamp"].shift(2)

        valid_15m = time_diff.between(10, 20)

        diff_30m = (
            group["timestamp"] - previous_2_time
        ).dt.total_seconds() / 60

        valid_30m = diff_30m.between(25, 35)

        group["speed_ratio_change_15m"] = (
            group["current_speed_ratio"] - previous_ratio
        ).where(valid_15m, 0.0)

        group["speed_ratio_change_30m"] = (
            group["current_speed_ratio"] - previous_2_ratio
        ).where(valid_30m, 0.0)

        group["has_15m_history"] = valid_15m.astype(int)
        group["has_30m_history"] = valid_30m.astype(int)

        result.append(group)

    return pd.concat(result, ignore_index=True)


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    required = [
        "timestamp",
        "segment_id",
        "segment_name",
        "current_speed_ratio",
        "current_speed",
        "free_flow_speed",
        "hour_sin",
        "hour_cos",
        "day_of_week_sin",
        "day_of_week_cos",
        "is_weekend",
        "temperature",
        "humidity",
        "precipitation",
        "wind_speed",
    ]

    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], utc=True, errors="coerce"
    )

    numeric_columns = [
        column for column in required
        if column not in ["timestamp", "segment_id", "segment_name"]
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=required).copy()

    df = df.sort_values(
        ["segment_id", "timestamp"]
    ).reset_index(drop=True)

    df = prepare_features(df)

    training_rows = []
    episodes = []

    censored_count = 0
    episode_counter = 0

    for segment_id, group in df.groupby("segment_id", sort=True):

        group = group.sort_values("timestamp")

        active_rows = []
        active_start = None
        previous_timestamp = None

        for _, row in group.iterrows():

            timestamp = row["timestamp"]
            ratio = float(row["current_speed_ratio"])

            # A large observation gap makes the episode incomplete.
            if active_start is not None:

                gap = (
                    timestamp - previous_timestamp
                ).total_seconds() / 60

                if gap > MAX_GAP_MINUTES:
                    censored_count += 1
                    active_rows = []
                    active_start = None

            if active_start is None:

                if ratio <= START_THRESHOLD:
                    active_start = timestamp
                    active_rows = [row]

            else:

                if ratio >= RECOVERY_THRESHOLD:

                    recovery_time = timestamp

                    duration = (
                        recovery_time - active_start
                    ).total_seconds() / 60

                    episode_counter += 1

                    episode_id = (
                        f"{segment_id}_{episode_counter:04d}"
                    )

                    episodes.append({
                        "episode_id": episode_id,
                        "segment_id": segment_id,
                        "segment_name": row["segment_name"],
                        "start_time": active_start,
                        "recovery_time": recovery_time,
                        "total_duration_minutes": duration,
                        "observations": len(active_rows),
                    })

                    for observation in active_rows:

                        elapsed = (
                            observation["timestamp"] - active_start
                        ).total_seconds() / 60

                        remaining = (
                            recovery_time - observation["timestamp"]
                        ).total_seconds() / 60

                        record = {
                            column: observation[column]
                            for column in FEATURES
                            if column != "elapsed_congestion_minutes"
                        }

                        record.update({
                            "episode_id": episode_id,
                            "timestamp": observation["timestamp"],
                            "elapsed_congestion_minutes": elapsed,
                            TARGET: remaining,
                        })

                        training_rows.append(record)

                    active_rows = []
                    active_start = None

                else:
                    active_rows.append(row)

            previous_timestamp = timestamp

        # Do not label unfinished episodes as recovered.
        if active_start is not None:
            censored_count += 1

    dataset = pd.DataFrame(training_rows)
    episode_df = pd.DataFrame(episodes)

    if dataset.empty:
        raise ValueError("No completed congestion episodes found.")

    dataset = dataset[
        ["episode_id", "timestamp"] + FEATURES + [TARGET]
    ]

    dataset.to_csv(OUTPUT_FILE, index=False)
    episode_df.to_csv(EPISODES_FILE, index=False)

    metadata = {
        "source": INPUT_FILE.name,
        "is_synthetic": True,
        "start_threshold": START_THRESHOLD,
        "recovery_threshold": RECOVERY_THRESHOLD,
        "max_gap_minutes": MAX_GAP_MINUTES,
        "completed_episodes": len(episode_df),
        "censored_episodes": censored_count,
        "training_observations": len(dataset),
        "number_of_segments": int(dataset["segment_id"].nunique()),
        "target": TARGET,
        "features": FEATURES,
    }

    with open(METADATA_FILE, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("=== CONGESTION DURATION DATASET ===")
    print("Completed episodes:", len(episode_df))
    print("Censored episodes:", censored_count)
    print("Training observations:", len(dataset))
    print("Roads:", dataset["segment_id"].nunique())

    print("\nRemaining duration statistics:")
    print(dataset[TARGET].describe().round(2))

    print("\nEpisodes per road:")
    print(
        episode_df.groupby("segment_id")["episode_id"]
        .count()
    )

    print("\nObservations per episode:")
    print(episode_df["observations"].describe().round(2))

    print("\nSaved:")
    print(OUTPUT_FILE)
    print(EPISODES_FILE)
    print(METADATA_FILE)


if __name__ == "__main__":
    main()
