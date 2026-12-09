"""Replay the saved congestion-duration model on historical traffic snapshots."""

from collections import Counter
from pathlib import Path
import json
import sys
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from congestion_duration_predictor import (  # noqa: E402
    FEATURES,
    MAX_GAP_MINUTES as PREDICTOR_MAX_GAP_MINUTES,
    RECOVERY_THRESHOLD,
    START_THRESHOLD,
    predict_remaining_duration,
)


DATA_DIR = ROOT / "data"
SNAPSHOT_FILE = DATA_DIR / "traffic_snapshots.csv"
MODEL_FILE = ROOT / "models" / "congestion_duration_forecaster.joblib"
OUTPUT_FILE = DATA_DIR / "real_congestion_duration_replay.csv"
SUMMARY_FILE = DATA_DIR / "real_congestion_duration_replay_summary.json"

SEGMENTS = (
    "djunjunan",
    "buahbatu",
    "setiabudi",
    "amir_machmud",
    "cibiru",
)
MAX_GAP_MINUTES = 22.5
TIMEZONE = ZoneInfo("Asia/Jakarta")

OUTPUT_COLUMNS = [
    "segment_id",
    "episode_id",
    "prediction_timestamp",
    "current_speed_ratio",
    "elapsed_congestion_minutes",
    "speed_ratio_change_30m",
    "predicted_remaining_minutes",
    "remaining_duration_lower_bound_min",
    "remaining_duration_upper_bound_min",
    "midpoint_error_minutes",
    "interval_consistent",
]

REQUIRED_SNAPSHOT_COLUMNS = [
    "segment_id",
    "collected_at",
    "traffic_status",
    "weather_status",
    "current_speed",
    "free_flow_speed",
    "temperature",
    "humidity",
    "precipitation",
    "wind_speed",
]


class InvalidModelFeatures(ValueError):
    """Raised when the existing inference function builds invalid features."""


class ValidatingModel:
    """Validate the existing predictor's feature frame before model inference."""

    def __init__(self, model):
        self.model = model

    def predict(self, features):
        if list(features.columns) != FEATURES:
            raise InvalidModelFeatures(
                "model feature columns do not match the saved feature schema"
            )

        missing = features.columns[features.isna().any()].tolist()
        numeric = features.select_dtypes(include=[np.number])
        non_finite = numeric.columns[
            ~np.isfinite(numeric.to_numpy()).all(axis=0)
        ].tolist()
        invalid = sorted(set(missing + non_finite))
        if invalid:
            raise InvalidModelFeatures(
                f"required feature values are missing or non-finite: {invalid}"
            )

        return self.model.predict(features)


def load_snapshot_data(path=SNAPSHOT_FILE):
    """Read snapshots and retain only the five model-supported roads."""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    snapshots = pd.read_csv(path)
    missing = [
        column for column in REQUIRED_SNAPSHOT_COLUMNS
        if column not in snapshots.columns
    ]
    if missing:
        raise ValueError(f"Snapshot is missing required columns: {missing}")

    snapshots["segment_id"] = snapshots["segment_id"].astype(str)
    snapshots = snapshots[
        snapshots["segment_id"].isin(SEGMENTS)
    ].copy()

    snapshots["collected_at"] = pd.to_datetime(
        snapshots["collected_at"],
        utc=True,
        errors="coerce",
    )
    if "speed_ratio" in snapshots.columns:
        snapshots["speed_ratio"] = pd.to_numeric(
            snapshots["speed_ratio"],
            errors="coerce",
        )
    else:
        speed = pd.to_numeric(snapshots["current_speed"], errors="coerce")
        free_flow = pd.to_numeric(
            snapshots["free_flow_speed"], errors="coerce"
        )
        snapshots["speed_ratio"] = speed / free_flow

    return snapshots.reset_index(drop=True)


def _episode_record(segment_id, number, observations, classification, recovery):
    return {
        "segment_id": segment_id,
        "episode_id": f"{segment_id}_{number:04d}",
        "classification": classification,
        "observations": observations,
        "recovery_timestamp": recovery,
    }


def reconstruct_episodes(snapshots):
    """Classify observed episodes with a 22.5-minute continuity rule."""

    required = ["segment_id", "collected_at", "traffic_status", "speed_ratio"]
    missing = [column for column in required if column not in snapshots.columns]
    if missing:
        raise ValueError(f"Snapshot data is missing episode columns: {missing}")

    episodes = []
    for segment_id in SEGMENTS:
        road = snapshots[
            (snapshots["segment_id"].astype(str) == segment_id)
            & (snapshots["traffic_status"] == "success")
        ].copy()
        road["collected_at"] = pd.to_datetime(
            road["collected_at"], utc=True, errors="coerce"
        )
        road["speed_ratio"] = pd.to_numeric(
            road["speed_ratio"], errors="coerce"
        )
        road = road.dropna(subset=["collected_at", "speed_ratio"])
        if not road.empty:
            road = road[
                np.isfinite(road["speed_ratio"].to_numpy())
            ]
        road = (
            road.sort_values("collected_at")
            .drop_duplicates("collected_at", keep="last")
        )

        active_observations = []
        previous_timestamp = None
        episode_number = 0

        for _, row in road.iterrows():
            timestamp = row["collected_at"]
            ratio = float(row["speed_ratio"])

            if active_observations:
                gap_minutes = (
                    timestamp - previous_timestamp
                ).total_seconds() / 60
                if gap_minutes > MAX_GAP_MINUTES:
                    episode_number += 1
                    episodes.append(_episode_record(
                        segment_id,
                        episode_number,
                        active_observations,
                        "interrupted",
                        None,
                    ))
                    active_observations = []

            if not active_observations:
                if ratio <= START_THRESHOLD:
                    active_observations = [row]
            elif ratio >= RECOVERY_THRESHOLD:
                episode_number += 1
                episodes.append(_episode_record(
                    segment_id,
                    episode_number,
                    active_observations,
                    "recovered",
                    timestamp,
                ))
                active_observations = []
            else:
                active_observations.append(row)

            previous_timestamp = timestamp

        if active_observations:
            episode_number += 1
            episodes.append(_episode_record(
                segment_id,
                episode_number,
                active_observations,
                "ongoing",
                None,
            ))

    return episodes


def _validate_model_schema(model):
    model_features = getattr(model, "feature_names_in_", None)
    if model_features is not None and list(model_features) != FEATURES:
        raise ValueError(
            "Saved model feature schema does not match "
            "congestion_duration_predictor.FEATURES."
        )


def _metric_summary(records):
    if not records:
        return {
            "mae_against_interval_midpoint_minutes": None,
            "median_absolute_error_minutes": None,
            "percentage_within_observed_remaining_duration_interval": None,
        }

    errors = np.asarray(
        [record["midpoint_error_minutes"] for record in records],
        dtype=float,
    )
    consistent = sum(record["interval_consistent"] for record in records)
    return {
        "mae_against_interval_midpoint_minutes": float(
            np.mean(np.abs(errors))
        ),
        "median_absolute_error_minutes": float(
            np.median(np.abs(errors))
        ),
        "percentage_within_observed_remaining_duration_interval": float(
            100 * consistent / len(records)
        ),
    }


def evaluate_replay(snapshots, model):
    """Evaluate recovered episodes using only history available at each time."""

    _validate_model_schema(model)
    episodes = reconstruct_episodes(snapshots)
    validating_model = ValidatingModel(model)

    episode_counts = {
        "recovered": Counter(),
        "interrupted": Counter(),
        "ongoing": Counter(),
    }
    per_road = {
        segment_id: {
            "recovered_episode_count": 0,
            "interrupted_episode_count": 0,
            "ongoing_episode_count": 0,
            "candidate_prediction_count": 0,
            "eligible_prediction_count": 0,
            "skipped_prediction_count": 0,
            "skipped_prediction_reasons": {},
            "_records": [],
        }
        for segment_id in SEGMENTS
    }

    records = []
    skipped_predictions = []
    skipped_reasons = Counter()
    candidate_count = 0

    for episode in episodes:
        classification = episode["classification"]
        road_id = episode["segment_id"]
        episode_counts[classification][road_id] += 1
        per_road[road_id][f"{classification}_episode_count"] += 1

        if classification != "recovered":
            continue

        recovery_timestamp = episode["recovery_timestamp"]
        last_congested_timestamp = episode["observations"][-1][
            "collected_at"
        ]
        road_history = snapshots[
            snapshots["segment_id"].astype(str) == road_id
        ]

        for observation in episode["observations"]:
            prediction_timestamp = observation["collected_at"]
            candidate_count += 1
            road_summary = per_road[road_id]
            road_summary["candidate_prediction_count"] += 1

            history = road_history[
                road_history["collected_at"].notna()
                & (road_history["collected_at"] <= prediction_timestamp)
            ].copy()

            try:
                result = predict_remaining_duration(
                    history,
                    road_id,
                    validating_model,
                    now=prediction_timestamp + pd.Timedelta(minutes=1),
                )
            except InvalidModelFeatures as error:
                reason = f"invalid_model_features: {error}"
                skipped_reasons[reason] += 1
                skipped_predictions.append({
                    "segment_id": road_id,
                    "episode_id": episode["episode_id"],
                    "prediction_timestamp": prediction_timestamp
                    .tz_convert(TIMEZONE)
                    .isoformat(),
                    "reason": reason,
                })
                road_summary["skipped_prediction_count"] += 1
                road_reasons = road_summary["skipped_prediction_reasons"]
                road_reasons[reason] = road_reasons.get(reason, 0) + 1
                continue

            if result["status"] != "prediction":
                reason = f"{result['status']}: {result['message']}"
                skipped_reasons[reason] += 1
                skipped_predictions.append({
                    "segment_id": road_id,
                    "episode_id": episode["episode_id"],
                    "prediction_timestamp": prediction_timestamp
                    .tz_convert(TIMEZONE)
                    .isoformat(),
                    "reason": reason,
                })
                road_summary["skipped_prediction_count"] += 1
                road_reasons = road_summary["skipped_prediction_reasons"]
                road_reasons[reason] = road_reasons.get(reason, 0) + 1
                continue

            prediction = float(result["remaining_duration_minutes"])
            lower_bound = max(
                0.0,
                (
                    last_congested_timestamp - prediction_timestamp
                ).total_seconds() / 60,
            )
            upper_bound = (
                recovery_timestamp - prediction_timestamp
            ).total_seconds() / 60
            midpoint = (lower_bound + upper_bound) / 2
            feature_row = result["input_features"].iloc[0]
            record = {
                "segment_id": road_id,
                "episode_id": episode["episode_id"],
                "prediction_timestamp": prediction_timestamp
                .tz_convert(TIMEZONE)
                .isoformat(),
                "current_speed_ratio": float(
                    result["current_speed_ratio"]
                ),
                "elapsed_congestion_minutes": float(
                    result["elapsed_congestion_minutes"]
                ),
                "speed_ratio_change_30m": float(
                    feature_row["speed_ratio_change_30m"]
                ),
                "predicted_remaining_minutes": prediction,
                "remaining_duration_lower_bound_min": lower_bound,
                "remaining_duration_upper_bound_min": upper_bound,
                "midpoint_error_minutes": prediction - midpoint,
                "interval_consistent": (
                    lower_bound <= prediction <= upper_bound
                ),
            }
            records.append(record)
            road_summary["_records"].append(record)
            road_summary["eligible_prediction_count"] += 1

    summary = {
        "evaluation_scope": (
            "Small retrospective real-data replay; "
            "not an independent validation dataset."
        ),
        "input_snapshot": str(SNAPSHOT_FILE),
        "model": str(MODEL_FILE),
        "entry_threshold": START_THRESHOLD,
        "recovery_threshold": RECOVERY_THRESHOLD,
        "maximum_observation_gap_minutes": MAX_GAP_MINUTES,
        "predictor_maximum_episode_gap_minutes": PREDICTOR_MAX_GAP_MINUTES,
        "recovered_episode_count": sum(episode_counts["recovered"].values()),
        "interrupted_episode_count": sum(
            episode_counts["interrupted"].values()
        ),
        "ongoing_episode_count": sum(episode_counts["ongoing"].values()),
        "candidate_prediction_count": candidate_count,
        "eligible_prediction_count": len(records),
        "skipped_prediction_count": candidate_count - len(records),
        "skipped_prediction_reasons": dict(sorted(skipped_reasons.items())),
        "skipped_predictions": skipped_predictions,
        **_metric_summary(records),
        "per_road": {},
        "limitations": [
            "The model was trained and previously evaluated on synthetic episodes.",
            "This is a small retrospective replay, not an independent validation dataset.",
            "Recovery time is interval-censored between the last congested and first recovered observations.",
            "Midpoint error is predicted duration minus the observed interval midpoint.",
            "The unchanged predictor rejects active-history gaps over 20 minutes; candidates it rejects are reported as skipped.",
            "Only the five roads represented in the saved model were included.",
        ],
    }

    for segment_id, road_summary in per_road.items():
        road_records = road_summary.pop("_records")
        road_summary.update(_metric_summary(road_records))
        road_summary["skipped_prediction_reasons"] = dict(sorted(
            road_summary["skipped_prediction_reasons"].items()
        ))
        summary["per_road"][segment_id] = road_summary

    return pd.DataFrame(records, columns=OUTPUT_COLUMNS), summary


def write_results(records, summary, output_file=OUTPUT_FILE, summary_file=SUMMARY_FILE):
    output_file = Path(output_file)
    summary_file = Path(summary_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    records.to_csv(output_file, index=False)
    with summary_file.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)


def main():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(MODEL_FILE)

    snapshots = load_snapshot_data()
    model = joblib.load(MODEL_FILE)
    records, summary = evaluate_replay(snapshots, model)
    write_results(records, summary)

    print(json.dumps(summary, indent=2))
    print(f"\nReplay rows written: {len(records)}")
    print(f"CSV: {OUTPUT_FILE}")
    print(f"Summary: {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
