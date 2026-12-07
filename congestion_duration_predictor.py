
"""
Congestion Remaining-Duration Inference.

Uses historical traffic snapshots to reconstruct the
current congestion episode before predicting its
remaining duration.

Model training data: synthetic congestion episodes.
"""

from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


TIMEZONE = ZoneInfo("Asia/Jakarta")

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


def _number(value):
    """Convert a value to float, returning None if invalid."""

    result = pd.to_numeric(
        pd.Series([value]),
        errors="coerce",
    ).iloc[0]

    if pd.isna(result):
        return None

    return float(result)


def _local_timestamp(value):
    """Convert timestamp to Asia/Jakarta."""

    timestamp = pd.Timestamp(value)

    if timestamp.tzinfo is None:
        return timestamp.tz_localize(TIMEZONE)

    return timestamp.tz_convert(TIMEZONE)


def _time_difference_minutes(first, second):
    return (
        first - second
    ).total_seconds() / 60


def _empty_result(status, message):
    return {
        "status": status,
        "message": message,
        "prediction": None,
        "estimated_recovery_time": None,
    }


def predict_remaining_duration(
    history,
    segment_id,
    model,
    now=None,
):
    """
    Predict remaining congestion duration for one road.

    Parameters
    ----------
    history : pandas.DataFrame
        Historical traffic_snapshots.csv observations.

    segment_id : str
        Road identifier.

    model
        Loaded congestion_duration_forecaster.joblib.

    now : optional datetime
        Current time. Useful for testing.

    Returns
    -------
    dict
        Prediction status, elapsed duration, remaining
        duration, and estimated recovery timestamp.
    """

    if history is None or history.empty:
        return _empty_result(
            "insufficient_history",
            "No traffic history is available.",
        )

    required = [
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

    missing = [
        column for column in required
        if column not in history.columns
    ]

    if missing:
        raise ValueError(
            f"Missing history columns: {missing}"
        )

    df = history[
        history["segment_id"] == segment_id
    ].copy()

    if "speed_ratio" not in df.columns:
        df["speed_ratio"] = (
            pd.to_numeric(df["current_speed"], errors="coerce")
            / pd.to_numeric(df["free_flow_speed"], errors="coerce")
        )

    if df.empty:
        return _empty_result(
            "insufficient_history",
            f"No observations found for {segment_id}.",
        )

    df["collected_at"] = pd.to_datetime(
        df["collected_at"],
        utc=True,
        errors="coerce",
    )

    df["speed_ratio"] = pd.to_numeric(
        df["speed_ratio"],
        errors="coerce",
    )

    df = (
        df.dropna(subset=["collected_at", "speed_ratio"])
        .sort_values("collected_at")
        .drop_duplicates("collected_at", keep="last")
        .reset_index(drop=True)
    )

    if df.empty:
        return _empty_result(
            "insufficient_history",
            "No valid traffic observations.",
        )

    current = df.iloc[-1]

    # ------------------------------------------------
    # 1. DATA FRESHNESS
    # ------------------------------------------------

    current_time = _local_timestamp(
        current["collected_at"]
    )

    if now is None:
        reference_time = pd.Timestamp.now(tz=TIMEZONE)
    else:
        reference_time = _local_timestamp(now)

    age_minutes = max(
        0,
        (reference_time - current_time).total_seconds() / 60,
    )

    if age_minutes > 30:
        return _empty_result(
            "stale_data",
            f"Latest observation is {age_minutes:.0f} minutes old.",
        )

    if current["traffic_status"] != "success":
        return _empty_result(
            "traffic_unavailable",
            "Current traffic information is unavailable.",
        )

    current_ratio = float(current["speed_ratio"])

    # ------------------------------------------------
    # 2. CURRENT CONGESTION STATUS
    # ------------------------------------------------

    if current_ratio >= RECOVERY_THRESHOLD:
        return {
            "status": "no_congestion",
            "message": "No active congestion detected.",
            "current_speed_ratio": current_ratio,
            "prediction": None,
            "estimated_recovery_time": None,
        }

    # ------------------------------------------------
    # 3. IDENTIFY CURRENT EPISODE
    # ------------------------------------------------

    # The latest observation must belong to an episode
    # that previously crossed the entry threshold.

    recovery_indices = df.index[
        df["speed_ratio"] >= RECOVERY_THRESHOLD
    ].tolist()

    last_recovery_index = (
        recovery_indices[-1]
        if recovery_indices
        else -1
    )

    active_history = df.iloc[
        last_recovery_index + 1:
    ].copy()

    entry_indices = active_history.index[
        active_history["speed_ratio"] <= START_THRESHOLD
    ].tolist()

    if not entry_indices:
        return _empty_result(
            "insufficient_history",
            "Congestion is present, but its starting point "
            "was not observed.",
        )

    episode_start_index = entry_indices[0]

    episode_history = df.loc[
        episode_start_index:
    ].copy()

    # ------------------------------------------------
    # 4. VERIFY EPISODE CONTINUITY
    # ------------------------------------------------

    interval_minutes = (
        episode_history["collected_at"]
        .diff()
        .dt.total_seconds()
        / 60
    )

    if (
        interval_minutes.dropna() > MAX_GAP_MINUTES
    ).any():

        return _empty_result(
            "insufficient_history",
            "Observation gaps make the congestion duration "
            "uncertain.",
        )

    start_time = _local_timestamp(
        episode_history.iloc[0]["collected_at"]
    )

    elapsed_minutes = _time_difference_minutes(
        current_time,
        start_time,
    )

    # ------------------------------------------------
    # 5. PREPARE LAG FEATURES
    # ------------------------------------------------

    speed_ratios = df["speed_ratio"].tolist()
    timestamps = df["collected_at"].tolist()

    speed_change_15m = 0.0
    speed_change_30m = 0.0

    has_15m_history = 0
    has_30m_history = 0

    if len(df) >= 2:

        interval_15 = (
            timestamps[-1] - timestamps[-2]
        ).total_seconds() / 60

        if 10 <= interval_15 <= 20:

            speed_change_15m = (
                speed_ratios[-1] - speed_ratios[-2]
            )

            has_15m_history = 1

    if len(df) >= 3:

        interval_30 = (
            timestamps[-1] - timestamps[-3]
        ).total_seconds() / 60

        if 25 <= interval_30 <= 35:

            speed_change_30m = (
                speed_ratios[-1] - speed_ratios[-3]
            )

            has_30m_history = 1

    # ------------------------------------------------
    # 6. VALIDATE WEATHER
    # ------------------------------------------------

    if current["weather_status"] != "success":
        return _empty_result(
            "weather_unavailable",
            "Current weather information is unavailable.",
        )

    weather = {
        "temperature": _number(current["temperature"]),
        "humidity": _number(current["humidity"]),
        "precipitation": _number(current["precipitation"]),
        "wind_speed": _number(current["wind_speed"]),
    }

    if any(value is None for value in weather.values()):
        return _empty_result(
            "weather_unavailable",
            "Weather features are incomplete.",
        )

    speed = _number(current["current_speed"])
    free_flow = _number(current["free_flow_speed"])

    if speed is None or free_flow is None or free_flow <= 0:
        return _empty_result(
            "traffic_unavailable",
            "Speed information is invalid.",
        )

    # Match the model's synthetic training range.
    model_ratio = float(
        np.clip(current_ratio, 0.20, 1.00)
    )

    model_speed = model_ratio * free_flow

    # ------------------------------------------------
    # 7. BUILD MODEL INPUT
    # ------------------------------------------------

    hour = (
        current_time.hour
        + current_time.minute / 60
        + current_time.second / 3600
    )

    day = current_time.dayofweek

    hour_angle = 2 * np.pi * hour / 24
    day_angle = 2 * np.pi * day / 7

    features = pd.DataFrame([{
        "segment_id": segment_id,
        "current_speed_ratio": model_ratio,
        "current_speed": model_speed,
        "free_flow_speed": free_flow,

        "elapsed_congestion_minutes": elapsed_minutes,

        "speed_ratio_change_15m": speed_change_15m,
        "speed_ratio_change_30m": speed_change_30m,

        "has_15m_history": has_15m_history,
        "has_30m_history": has_30m_history,

        "hour_sin": np.sin(hour_angle),
        "hour_cos": np.cos(hour_angle),

        "day_of_week_sin": np.sin(day_angle),
        "day_of_week_cos": np.cos(day_angle),

        "is_weekend": int(day >= 5),

        **weather,
    }])[FEATURES]

    # ------------------------------------------------
    # 8. PREDICT REMAINING DURATION
    # ------------------------------------------------

    prediction = float(
        model.predict(features)[0]
    )

    prediction = max(0.0, prediction)

    recovery_time = (
        current_time
        + pd.Timedelta(minutes=prediction)
    )

    return {
        "status": "prediction",
        "message": "Congestion duration estimated.",

        "segment_id": segment_id,

        "current_speed_ratio": current_ratio,
        "elapsed_congestion_minutes": elapsed_minutes,

        "remaining_duration_minutes": prediction,

        "estimated_recovery_time": recovery_time,

        "source_timestamp": current_time,

        "input_features": features,
    }
