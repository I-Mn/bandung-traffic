
"""
Multi-Horizon Short-Term Traffic Inference.

Input:
    Current TomTom traffic and Open-Meteo observations.

Output:
    Predicted speed ratios and speeds for 15 to 180 minutes.

Model:
    Multi-output Random Forest trained on synthetic data.
"""

from datetime import timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


TIMEZONE = ZoneInfo("Asia/Jakarta")

HORIZONS = list(range(15, 181, 15))

FEATURES = [
    "segment_id",
    "free_flow_speed",
    "current_speed",
    "current_speed_ratio",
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


def build_features(observation):
    """
    Build one input row using the same features as training.
    """

    if not observation.get("traffic_ok"):
        raise ValueError(
            "Current traffic data is unavailable."
        )

    if not observation.get("weather_ok"):
        raise ValueError(
            "Current weather data is unavailable."
        )

    speed = observation.get("speed")
    free_flow = observation.get("free_flow")

    weather_values = [
        observation.get("temperature"),
        observation.get("humidity"),
        observation.get("precipitation"),
        observation.get("wind"),
    ]

    if speed is None or free_flow is None:
        raise ValueError(
            "Traffic speed information is incomplete."
        )

    if free_flow <= 0:
        raise ValueError(
            "Invalid free-flow speed."
        )

    if any(value is None for value in weather_values):
        raise ValueError(
            "Weather information is incomplete."
        )

    timestamp = pd.Timestamp(
        observation["collected_at"]
    )

    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(TIMEZONE)
    else:
        timestamp = timestamp.tz_convert(TIMEZONE)

    actual_ratio = speed / free_flow

    # Match the input clipping convention used by
    # the existing short-term dashboard.
    model_ratio = float(
        np.clip(actual_ratio, 0.20, 1.00)
    )

    model_speed = model_ratio * free_flow

    hour = (
        timestamp.hour
        + timestamp.minute / 60
        + timestamp.second / 3600
    )

    day = timestamp.dayofweek

    hour_angle = 2 * np.pi * hour / 24
    day_angle = 2 * np.pi * day / 7

    features = pd.DataFrame([{
        "segment_id": observation["id"],

        "free_flow_speed": free_flow,
        "current_speed": model_speed,
        "current_speed_ratio": model_ratio,

        "hour_sin": np.sin(hour_angle),
        "hour_cos": np.cos(hour_angle),

        "day_of_week_sin": np.sin(day_angle),
        "day_of_week_cos": np.cos(day_angle),

        "is_weekend": int(day >= 5),

        "temperature": observation["temperature"],
        "humidity": observation["humidity"],
        "precipitation": observation["precipitation"],
        "wind_speed": observation["wind"],
    }])[FEATURES]

    return features, timestamp, actual_ratio


def predict_multi_horizon(model, observation):
    """
    Generate predictions for all 12 horizons.

    Returns a dictionary keyed by horizon minutes.
    """

    features, timestamp, actual_ratio = (
        build_features(observation)
    )

    raw_predictions = np.asarray(
        model.predict(features),
        dtype=float,
    )

    if raw_predictions.shape != (1, len(HORIZONS)):
        raise ValueError(
            "Unexpected model output shape: "
            f"{raw_predictions.shape}. "
            f"Expected (1, {len(HORIZONS)})."
        )

    ratios = np.clip(
        raw_predictions[0],
        0.20,
        1.05,
    )

    free_flow = observation["free_flow"]

    forecasts = {}

    for horizon, ratio in zip(HORIZONS, ratios):

        target_time = (
            timestamp
            + pd.Timedelta(minutes=horizon)
        )

        predicted_speed = float(
            ratio * free_flow
        )

        forecasts[horizon] = {
            "speed": predicted_speed,
            "ratio": float(ratio),
            "time": target_time,
            "horizon_minutes": horizon,
        }

    return {
        "segment_id": observation["id"],
        "segment_name": observation["name"],
        "source_timestamp": timestamp,
        "input_was_clipped": (
            actual_ratio < 0.20
            or actual_ratio > 1.00
        ),
        "forecasts": forecasts,
    }
