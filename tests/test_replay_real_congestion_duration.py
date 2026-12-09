import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from congestion_duration_predictor import FEATURES
from scripts import replay_real_congestion_duration as replay


class RecordingModel:
    feature_names_in_ = FEATURES

    def __init__(self, prediction=50.0):
        self.prediction = prediction
        self.inputs = []

    def predict(self, features):
        self.inputs.append(features.copy())
        return [self.prediction]


def snapshot(segment_id, timestamp, ratio, **overrides):
    timestamp = pd.Timestamp(timestamp)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    row = {
        "segment_id": segment_id,
        "collected_at": timestamp,
        "traffic_status": "success",
        "weather_status": "success",
        "current_speed": ratio * 40,
        "free_flow_speed": 40,
        "speed_ratio": ratio,
        "temperature": 20,
        "humidity": 70,
        "precipitation": 0,
        "wind_speed": 2,
    }
    row.update(overrides)
    return row


def recovered_episode(segment_id="djunjunan", start="2026-01-01 08:00"):
    start_time = pd.Timestamp(start, tz="UTC")
    return [
        snapshot(segment_id, start_time, 0.95),
        snapshot(segment_id, start_time + pd.Timedelta(minutes=15), 0.78),
        snapshot(segment_id, start_time + pd.Timedelta(minutes=30), 0.72),
        snapshot(segment_id, start_time + pd.Timedelta(minutes=45), 0.77),
        snapshot(segment_id, start_time + pd.Timedelta(minutes=60), 0.87),
    ]


class RealCongestionReplayTests(unittest.TestCase):
    def test_only_five_supported_roads_are_loaded(self):
        rows = recovered_episode()
        rows.extend(recovered_episode("soekarno_hatta_kopo"))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "snapshots.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            loaded = replay.load_snapshot_data(path)

        self.assertEqual(set(loaded["segment_id"]), {"djunjunan"})

    def test_replays_recovered_episode_with_interval_censored_targets(self):
        snapshots = pd.DataFrame(recovered_episode())
        model = RecordingModel(prediction=50)

        records, summary = replay.evaluate_replay(snapshots, model)

        self.assertEqual(summary["recovered_episode_count"], 1)
        self.assertEqual(summary["eligible_prediction_count"], 3)
        self.assertEqual(summary["skipped_prediction_count"], 0)
        self.assertEqual(len(model.inputs), 3)
        self.assertEqual(list(model.inputs[0].columns), FEATURES)

        first = records.iloc[0]
        self.assertEqual(first["current_speed_ratio"], 0.78)
        self.assertEqual(first["remaining_duration_lower_bound_min"], 30)
        self.assertEqual(first["remaining_duration_upper_bound_min"], 45)
        self.assertEqual(first["midpoint_error_minutes"], 12.5)
        self.assertFalse(first["interval_consistent"])

    def test_prediction_features_use_no_future_observations(self):
        snapshots = pd.DataFrame(recovered_episode())
        model = RecordingModel()

        replay.evaluate_replay(snapshots, model)

        self.assertEqual(
            model.inputs[0].iloc[0]["current_speed_ratio"],
            0.78,
        )
        self.assertEqual(
            model.inputs[0].iloc[0]["elapsed_congestion_minutes"],
            0,
        )

    def test_missing_current_weather_is_reported_as_skipped(self):
        rows = recovered_episode()
        rows[2]["weather_status"] = "error"
        snapshots = pd.DataFrame(rows)

        records, summary = replay.evaluate_replay(
            snapshots,
            RecordingModel(),
        )

        self.assertEqual(len(records), 2)
        self.assertEqual(summary["skipped_prediction_count"], 1)
        self.assertEqual(len(summary["skipped_predictions"]), 1)
        self.assertEqual(
            summary["skipped_predictions"][0]["segment_id"],
            "djunjunan",
        )
        self.assertEqual(
            summary["skipped_prediction_reasons"],
            {"weather_unavailable: Current weather information is unavailable.": 1},
        )

    def test_invalid_required_feature_is_rejected_before_model_prediction(self):
        model = RecordingModel()
        features = pd.DataFrame([{
            feature: ("djunjunan" if feature == "segment_id" else 1.0)
            for feature in FEATURES
        }])
        features.loc[0, "temperature"] = float("nan")

        with self.assertRaisesRegex(
            replay.InvalidModelFeatures,
            "temperature",
        ):
            replay.ValidatingModel(model).predict(features)

        self.assertEqual(model.inputs, [])

    def test_gap_classifies_interrupted_and_ongoing_episodes(self):
        start = pd.Timestamp("2026-01-01 08:00", tz="UTC")
        snapshots = pd.DataFrame([
            snapshot("djunjunan", start, 0.95),
            snapshot("djunjunan", start + pd.Timedelta(minutes=15), 0.75),
            snapshot("djunjunan", start + pd.Timedelta(minutes=40), 0.74),
            snapshot("djunjunan", start + pd.Timedelta(minutes=55), 0.72),
        ])

        _, summary = replay.evaluate_replay(snapshots, RecordingModel())

        self.assertEqual(summary["interrupted_episode_count"], 1)
        self.assertEqual(summary["ongoing_episode_count"], 1)
        self.assertEqual(summary["recovered_episode_count"], 0)
        self.assertEqual(summary["eligible_prediction_count"], 0)

    def test_22_5_minute_episode_rule_keeps_predictor_rejection_visible(self):
        start = pd.Timestamp("2026-01-01 08:00", tz="UTC")
        snapshots = pd.DataFrame([
            snapshot("djunjunan", start, 0.95),
            snapshot("djunjunan", start + pd.Timedelta(minutes=15), 0.75),
            snapshot("djunjunan", start + pd.Timedelta(minutes=37), 0.74),
            snapshot("djunjunan", start + pd.Timedelta(minutes=52), 0.88),
        ])

        records, summary = replay.evaluate_replay(snapshots, RecordingModel())

        self.assertEqual(summary["recovered_episode_count"], 1)
        self.assertEqual(summary["eligible_prediction_count"], 1)
        self.assertEqual(summary["skipped_prediction_count"], 1)
        self.assertEqual(
            summary["skipped_prediction_reasons"],
            {
                "insufficient_history: Observation gaps make the congestion duration uncertain.": 1
            },
        )
        self.assertEqual(len(records), 1)

    def test_summary_is_json_serializable_and_writes_requested_schema(self):
        records, summary = replay.evaluate_replay(
            pd.DataFrame(recovered_episode()),
            RecordingModel(),
        )
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "replay.csv"
            json_path = Path(directory) / "summary.json"
            replay.write_results(records, summary, csv_path, json_path)

            written = pd.read_csv(csv_path)
            written_summary = json.loads(json_path.read_text(encoding="utf-8"))

        self.assertEqual(list(written.columns), replay.OUTPUT_COLUMNS)
        self.assertEqual(written_summary["eligible_prediction_count"], 3)
        self.assertIn("not an independent validation dataset", written_summary["evaluation_scope"])


if __name__ == "__main__":
    unittest.main()
