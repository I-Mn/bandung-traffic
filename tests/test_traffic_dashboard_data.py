import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from congestion_duration_predictor import predict_remaining_duration
from date_forecaster import predict_date_based
from multi_horizon_predictor import HORIZONS, predict_multi_horizon
from traffic_dashboard_data import (
    MODEL_SUPPORTED_ROAD_IDS,
    build_current_observations,
    get_duration_history,
    is_model_supported,
    load_road_catalog,
    observation_timeline,
    selectable_road_ids,
    summarize_observed_congestion,
)


ROOT = Path(__file__).resolve().parents[1]
TIMEZONE = ZoneInfo("Asia/Jakarta")


def snapshot(
    segment_id,
    collected_at,
    traffic_status="success",
    speed=28,
    free_flow=40,
    weather_status="success",
    traffic_error="",
    temperature=24,
):
    return {
        "segment_id": segment_id,
        "collected_at": collected_at,
        "traffic_status": traffic_status,
        "traffic_error": traffic_error,
        "current_speed": speed,
        "free_flow_speed": free_flow,
        "speed_ratio": speed / free_flow if speed is not None else None,
        "weather_status": weather_status,
        "temperature": temperature,
        "humidity": 75,
        "precipitation": 0.0,
        "rain": 0.0,
        "wind_speed": 2.0,
    }


class MultiHorizonModel:
    def __init__(self, ratio=0.7):
        self.ratio = ratio
        self.last_features = None

    def predict(self, features):
        self.last_features = features.copy()
        return np.full((len(features), len(HORIZONS)), self.ratio)


class DurationModel:
    def predict(self, features):
        self.last_features = features.copy()
        return np.array([42.0])


class DateForecastModel:
    def predict(self, features):
        self.last_features = features.copy()
        return np.array([0.7])


class TrafficDashboardDataTests(unittest.TestCase):
    def setUp(self):
        self.roads = load_road_catalog(
            ROOT / "data" / "duration_monitoring_roads.csv"
        )

    def test_all_16_active_roads_and_metadata_are_selectable(self):
        ids = selectable_road_ids(self.roads)
        self.assertEqual(len(ids), 16)
        self.assertEqual(len(set(ids)), 16)
        self.assertTrue(all(road["admin_region"] for road in self.roads))
        self.assertIn("jatinangor", ids)

    def test_model_support_is_separate_from_16_road_coverage(self):
        self.assertEqual(len(MODEL_SUPPORTED_ROAD_IDS["short_term"]), 16)
        self.assertEqual(len(MODEL_SUPPORTED_ROAD_IDS["date_based"]), 16)
        self.assertEqual(len(MODEL_SUPPORTED_ROAD_IDS["duration"]), 5)

        self.assertTrue(is_model_supported("cibiru", "short_term"))
        self.assertTrue(is_model_supported("jatinangor", "short_term"))
        self.assertTrue(is_model_supported("jatinangor", "date_based"))
        self.assertTrue(is_model_supported("cibiru", "duration"))
        self.assertFalse(is_model_supported("jatinangor", "duration"))

    def test_latest_valid_observation_survives_later_failed_attempt(self):
        history = pd.DataFrame([
            snapshot("djunjunan", "2026-12-09T01:00:00+07:00"),
            snapshot(
                "djunjunan",
                "2026-12-09T01:15:00+07:00",
                traffic_status="error",
                speed=None,
                free_flow=None,
                traffic_error="timeout",
                weather_status="error",
            ),
        ])
        roads = [next(road for road in self.roads if road["segment_id"] == "djunjunan")]

        observation = build_current_observations(
            history,
            roads,
            now="2026-12-09T01:20:00+07:00",
        )["djunjunan"]

        self.assertEqual(observation["traffic_freshness"], "fresh")
        self.assertEqual(observation["speed"], 28)
        self.assertEqual(observation["speed_ratio"], 0.7)
        self.assertEqual(observation["last_attempt_status"], "error")
        self.assertTrue(observation["latest_attempt_failed"])
        self.assertTrue(observation["latest_attempt_unusable"])
        self.assertTrue(observation["weather_ok"])
        self.assertEqual(observation["temperature"], 24)

    def test_incomplete_successful_observation_does_not_replace_valid_reading(self):
        history = pd.DataFrame([
            snapshot("djunjunan", "2026-12-09T01:00:00+07:00"),
            snapshot(
                "djunjunan",
                "2026-12-09T01:15:00+07:00",
                speed=None,
                free_flow=None,
            ),
        ])
        road = next(road for road in self.roads if road["segment_id"] == "djunjunan")

        observation = build_current_observations(
            history,
            [road],
            now="2026-12-09T01:20:00+07:00",
        )["djunjunan"]

        self.assertEqual(observation["speed"], 28)
        self.assertEqual(observation["last_attempt_status"], "success")
        self.assertFalse(observation["latest_attempt_failed"])
        self.assertTrue(observation["latest_attempt_unusable"])

    def test_stale_and_unavailable_states_are_distinguished(self):
        road = next(road for road in self.roads if road["segment_id"] == "djunjunan")
        history = pd.DataFrame([
            snapshot("djunjunan", "2026-12-09T00:00:00+07:00"),
        ])
        stale = build_current_observations(
            history, [road], now="2026-12-09T01:00:00+07:00"
        )["djunjunan"]
        unavailable = build_current_observations(
            pd.DataFrame([
                snapshot(
                    "djunjunan",
                    "2026-12-09T01:00:00+07:00",
                    traffic_status="error",
                    speed=None,
                    free_flow=None,
                )
            ]),
            [road],
            now="2026-12-09T01:01:00+07:00",
        )["djunjunan"]

        self.assertEqual(stale["traffic_freshness"], "stale")
        self.assertEqual(stale["speed"], 28)
        self.assertEqual(unavailable["traffic_freshness"], "unavailable")
        self.assertIsNone(unavailable["speed"])

    def test_duration_history_uses_only_successful_traffic_rows(self):
        history = pd.DataFrame([
            snapshot("djunjunan", "2026-12-09T01:00:00+07:00", speed=28),
            snapshot(
                "djunjunan",
                "2026-12-09T01:15:00+07:00",
                traffic_status="error",
                speed=None,
                free_flow=None,
            ),
        ])
        road = next(road for road in self.roads if road["segment_id"] == "djunjunan")
        observation = build_current_observations(
            history, [road], now="2026-12-09T01:20:00+07:00"
        )["djunjunan"]

        duration_history = get_duration_history(
            history, "djunjunan", observation
        )

        self.assertEqual(len(duration_history), 1)
        self.assertEqual(duration_history.iloc[-1]["speed_ratio"], 0.7)

    def test_short_term_forecast_uses_existing_predictor(self):
        road = next(road for road in self.roads if road["segment_id"] == "djunjunan")
        history = pd.DataFrame([
            snapshot("djunjunan", "2026-12-09T01:00:00+07:00")
        ])
        observation = build_current_observations(
            history, [road], now="2026-12-09T01:01:00+07:00"
        )["djunjunan"]
        observation.update({
            "id": "djunjunan",
            "name": road["segment_name"],
            "collected_at": observation["last_success_at"],
        })
        model = MultiHorizonModel()

        result = predict_multi_horizon(model, observation)

        self.assertEqual(set(result["forecasts"]), set(HORIZONS))
        self.assertEqual(result["forecasts"][15]["speed"], 28.0)
        self.assertEqual(model.last_features.iloc[0]["segment_id"], "djunjunan")

    def test_date_forecast_keeps_existing_calendar_and_weather_pipeline(self):
        import date_forecaster

        model = DateForecastModel()
        target = datetime(2026, 12, 10, 10, tzinfo=TIMEZONE)
        weather = {
            "temperature": 24.0,
            "humidity": 70.0,
            "precipitation": 0.0,
            "rain_probability": 10.0,
            "wind_speed": 2.0,
        }
        with mock.patch.object(
            date_forecaster,
            "get_weather",
            return_value=(weather, "mock weather", None),
        ):
            result = predict_date_based(
                "djunjunan",
                target,
                model=model,
            )

        self.assertAlmostEqual(result["predicted_speed_ratio"], 0.7)
        self.assertEqual(result["weather_source"], "mock weather")
        self.assertEqual(result["segment_name"], "Dr. Djunjunan")

    def test_duration_predictor_and_observed_history_are_available(self):
        rows = [
            snapshot("djunjunan", "2026-12-09T01:00:00+07:00", speed=28),
            snapshot("djunjunan", "2026-12-09T01:15:00+07:00", speed=29),
            snapshot("djunjunan", "2026-12-09T01:30:00+07:00", speed=30),
        ]
        history = pd.DataFrame(rows)
        road = next(road for road in self.roads if road["segment_id"] == "djunjunan")
        observation = build_current_observations(
            history, [road], now="2026-12-09T01:35:00+07:00"
        )["djunjunan"]
        duration_history = get_duration_history(
            history, "djunjunan", observation
        )
        observed = summarize_observed_congestion(
            history, "djunjunan", now="2026-12-09T01:35:00+07:00"
        )
        model = DurationModel()

        result = predict_remaining_duration(
            duration_history,
            "djunjunan",
            model,
            now="2026-12-09T01:35:00+07:00",
        )

        self.assertEqual(observed["status"], "active")
        self.assertEqual(observed["elapsed_minutes"], 30.0)
        self.assertEqual(result["status"], "prediction")
        self.assertEqual(result["remaining_duration_minutes"], 42.0)

    def test_observation_timeline_contains_only_successful_rows(self):
        history = pd.DataFrame([
            snapshot("djunjunan", "2026-12-09T01:00:00+07:00"),
            snapshot(
                "djunjunan",
                "2026-12-09T01:15:00+07:00",
                traffic_status="error",
                speed=None,
                free_flow=None,
            ),
        ])
        timeline = observation_timeline(history, "djunjunan")

        self.assertEqual(len(timeline), 1)
        self.assertAlmostEqual(timeline.iloc[0]["Rasio kecepatan"], 0.7)


if __name__ == "__main__":
    unittest.main()
