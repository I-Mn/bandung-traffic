
"""
Date-Based Traffic Forecasting Engine.

Uses:
- Trained Random Forest pipeline
- Indonesian holiday calendar
- Open-Meteo hourly forecast (up to 16 days)
- Monthly synthetic weather climatology as fallback
- Verified local events from data/bandung_events.csv

All model predictions remain experimental because
the model was trained using synthetic traffic data.
"""

from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import requests


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

MODEL_FILE = MODEL_DIR / "date_traffic_forecaster.joblib"
HOLIDAY_FILE = DATA_DIR / "indonesia_holidays.csv"
EVENT_FILE = DATA_DIR / "bandung_events.csv"
CLIMATE_FILE = DATA_DIR / "date_weather_climatology.csv"

WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

TIMEZONE = ZoneInfo("Asia/Jakarta")

MODEL_START = date(2026, 1, 1)
MODEL_END = date(2027, 12, 31)

WEATHER_FORECAST_DAYS = 16

# Events with these statuses are treated as verified.
VERIFIED_EVENT_STATUSES = {
    "verified",
    "official",
    "confirmed",
    "official_skb",
    "terverifikasi",
    "resmi",
    "user_verified",
    "verified_by_user",
}

SEGMENTS = {
    "djunjunan": {
        "name": "Dr. Djunjunan",
        "latitude": -6.892643,
        "longitude": 107.585073,
        "free_flow_speed": 43,
    },
    "buahbatu": {
        "name": "Buah Batu",
        "latitude": -6.95793,
        "longitude": 107.63960,
        "free_flow_speed": 33,
    },
    "setiabudi": {
        "name": "Dr. Setiabudi",
        "latitude": -6.87078,
        "longitude": 107.59362,
        "free_flow_speed": 36,
    },
    "amir_machmud": {
        "name": "Amir Machmud",
        "latitude": -6.87724,
        "longitude": 107.548151,
        "free_flow_speed": 40,
    },
    "cibiru": {
        "name": "Jalan Cibiru",
        "latitude": -6.934598,
        "longitude": 107.719654,
        "free_flow_speed": 35,
    },
}


# These feature names and order must match training.
CATEGORICAL_FEATURES = [
    "segment_id",
]

NUMERIC_FEATURES = [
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

FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


# ==========================================
# 2. REFERENCE DATA
# ==========================================

def load_reference_data():
    """Load calendar, event, and weather climatology files."""

    for file_path in [
        HOLIDAY_FILE,
        EVENT_FILE,
        CLIMATE_FILE,
    ]:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required data file not found: {file_path}"
            )

    holidays = pd.read_csv(HOLIDAY_FILE)
    events = pd.read_csv(EVENT_FILE)
    climate = pd.read_csv(CLIMATE_FILE)

    required_holiday_columns = [
        "date",
        "calendar_type",
    ]

    required_event_columns = [
        "start_datetime",
        "end_datetime",
        "latitude",
        "longitude",
        "scale",
        "verification_status",
    ]

    required_climate_columns = [
        "month",
        "temperature",
        "humidity",
        "precipitation",
        "rain_probability",
        "wind_speed",
    ]

    for column in required_holiday_columns:
        if column not in holidays.columns:
            raise ValueError(
                f"Missing holiday column: {column}"
            )

    for column in required_event_columns:
        if column not in events.columns:
            raise ValueError(
                f"Missing event column: {column}"
            )

    for column in required_climate_columns:
        if column not in climate.columns:
            raise ValueError(
                f"Missing climate column: {column}"
            )

    holidays["date"] = pd.to_datetime(
        holidays["date"],
        errors="coerce",
    ).dt.date

    if holidays["date"].isna().any():
        raise ValueError(
            "Invalid dates found in holiday data."
        )

    if not holidays["calendar_type"].isin([
        "national_holiday",
        "joint_leave",
    ]).all():
        raise ValueError(
            "Unexpected calendar_type in holiday data."
        )

    return holidays, events, climate


# ==========================================
# 3. DATETIME HELPERS
# ==========================================

def normalize_datetime(value):
    """Convert a datetime to Asia/Jakarta and round to the hour."""

    timestamp = pd.Timestamp(value)

    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(TIMEZONE)
    else:
        timestamp = timestamp.tz_convert(TIMEZONE)

    return timestamp.floor("h")


# ==========================================
# 4. CALENDAR FEATURES
# ==========================================

def create_calendar_features(target_date, holidays):
    """Replicate calendar feature logic from the dataset generator."""

    national_dates = set(
        holidays.loc[
            holidays["calendar_type"] == "national_holiday",
            "date",
        ]
    )

    joint_dates = set(
        holidays.loc[
            holidays["calendar_type"] == "joint_leave",
            "date",
        ]
    )

    official_days = national_dates | joint_dates

    is_national = int(target_date in national_dates)
    is_joint = int(target_date in joint_dates)
    is_weekend = int(target_date.weekday() >= 5)

    is_pre_holiday = int(
        target_date + timedelta(days=1) in official_days
    )

    is_post_holiday = int(
        target_date - timedelta(days=1) in official_days
    )

    is_long_weekend = int(
        is_weekend == 1
        and any(
            target_date + timedelta(days=offset)
            in official_days
            for offset in [-2, -1, 1, 2]
        )
    )

    return {
        "is_weekend": is_weekend,
        "is_national_holiday": is_national,
        "is_joint_leave": is_joint,
        "is_pre_holiday": is_pre_holiday,
        "is_post_holiday": is_post_holiday,
        "is_long_weekend": is_long_weekend,
    }


# ==========================================
# 5. EVENT FEATURES
# ==========================================

def haversine_km(lat1, lon1, lat2, lon2):
    """Calculate distance between two coordinates in kilometres."""

    radius = 6371.0

    lat1, lon1, lat2, lon2 = np.radians([
        lat1, lon1, lat2, lon2
    ])

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    return float(
        2 * radius * np.arcsin(np.sqrt(a))
    )


def create_event_features(
    target_datetime,
    segment_id,
    events,
):
    """Calculate nearby event features using verified event records."""

    profile = SEGMENTS[segment_id]

    nearby = 0
    scale = 0.0
    distance = 15.0
    impact = 0.0

    active_events = []

    for _, event in events.iterrows():

        status = str(
            event.get("verification_status", "")
        ).strip().lower()

        if status not in VERIFIED_EVENT_STATUSES:
            continue

        try:
            start = normalize_datetime(
                event["start_datetime"]
            )

            end = normalize_datetime(
                event["end_datetime"]
            )

            latitude = float(event["latitude"])
            longitude = float(event["longitude"])
            event_scale = float(event["scale"])

        except (TypeError, ValueError, KeyError):
            continue

        if pd.isna(start) or pd.isna(end):
            continue

        if not start <= target_datetime < end:
            continue

        if not (-90 <= latitude <= 90):
            continue

        if not (-180 <= longitude <= 180):
            continue

        event_distance = haversine_km(
            profile["latitude"],
            profile["longitude"],
            latitude,
            longitude,
        )

        if event_distance > 10:
            continue

        event_scale = float(
            np.clip(event_scale, 1, 3)
        )

        event_impact = (
            event_scale
            * np.exp(-event_distance / 4)
        )

        nearby = 1

        scale = max(scale, event_scale)
        distance = min(distance, event_distance)
        impact = max(impact, event_impact)

        active_events.append({
            "name": event.get(
                "event_name",
                "Local event",
            ),
            "distance_km": event_distance,
            "scale": event_scale,
        })

    return {
        "event_nearby": nearby,
        "event_scale": scale,
        "event_distance_km": distance,
        "event_impact": impact,
        "active_events": active_events,
    }


# ==========================================
# 6. WEATHER
# ==========================================

def get_climatology_weather(target_month, climate):
    """Return monthly synthetic weather climatology."""

    match = climate[
        pd.to_numeric(
            climate["month"],
            errors="coerce",
        ) == target_month
    ]

    if match.empty:
        raise ValueError(
            f"No weather climatology for month {target_month}."
        )

    row = match.iloc[0]

    return {
        "temperature": float(row["temperature"]),
        "humidity": float(row["humidity"]),
        "precipitation": float(row["precipitation"]),
        "rain_probability": float(row["rain_probability"]),
        "wind_speed": float(row["wind_speed"]),
    }


def get_open_meteo_weather(target_datetime, segment):
    """Retrieve hourly weather forecast from Open-Meteo."""

    response = requests.get(
        WEATHER_URL,
        params={
            "latitude": segment["latitude"],
            "longitude": segment["longitude"],
            "hourly": (
                "temperature_2m,"
                "relative_humidity_2m,"
                "precipitation,"
                "precipitation_probability,"
                "wind_speed_10m"
            ),
            "timezone": "Asia/Jakarta",
            "forecast_days": WEATHER_FORECAST_DAYS,
        },
        timeout=20,
    )

    response.raise_for_status()

    payload = response.json()

    hourly = payload.get("hourly", {})
    times = hourly.get("time", [])

    requested_time = target_datetime.strftime(
        "%Y-%m-%dT%H:00"
    )

    try:
        index = times.index(requested_time)
    except ValueError:
        raise ValueError(
            "Open-Meteo does not provide the selected hour."
        )

    variables = {
        "temperature": "temperature_2m",
        "humidity": "relative_humidity_2m",
        "precipitation": "precipitation",
        "rain_probability": "precipitation_probability",
        "wind_speed": "wind_speed_10m",
    }

    weather = {}

    for output_name, api_name in variables.items():

        values = hourly.get(api_name, [])

        if index >= len(values):
            raise ValueError(
                f"Missing hourly weather variable: {api_name}"
            )

        value = values[index]

        if value is None:
            raise ValueError(
                f"Null hourly weather value: {api_name}"
            )

        weather[output_name] = float(value)

    return weather


def get_weather(
    target_datetime,
    segment,
    climate,
):
    """Use hourly forecast when available; otherwise use climatology."""

    now = pd.Timestamp.now(tz=TIMEZONE).floor("h")

    last_forecast_hour = (
        now + pd.Timedelta(days=15, hours=23)
    )

    if now <= target_datetime <= last_forecast_hour:

        try:
            weather = get_open_meteo_weather(
                target_datetime,
                segment,
            )

            return (
                weather,
                "Prakiraan per jam Open-Meteo",
                None,
            )

        except (
            requests.RequestException,
            ValueError,
            KeyError,
        ) as error:

            fallback = get_climatology_weather(
                target_datetime.month,
                climate,
            )

            return (
                fallback,
                "Klimatologi bulanan sintetis",
                str(error),
            )

    fallback = get_climatology_weather(
        target_datetime.month,
        climate,
    )

    return (
        fallback,
        "Klimatologi bulanan sintetis",
        "Tanggal berada di luar jangkauan prakiraan cuaca.",
    )


# ==========================================
# 7. BUILD MODEL INPUT
# ==========================================

def build_prediction_input(
    segment_id,
    target_datetime,
):
    """Build a feature row with the same structure as training."""

    if segment_id not in SEGMENTS:
        raise ValueError(
            f"Unknown segment: {segment_id}"
        )

    target_datetime = normalize_datetime(
        target_datetime
    )

    target_date = target_datetime.date()

    if not MODEL_START <= target_date <= MODEL_END:
        raise ValueError(
            "Selected date is outside the model's training period "
            "(2026-01-01 to 2027-12-31)."
        )

    holidays, events, climate = load_reference_data()

    segment = SEGMENTS[segment_id]

    calendar = create_calendar_features(
        target_date,
        holidays,
    )

    weather, weather_source, weather_error = get_weather(
        target_datetime,
        segment,
        climate,
    )

    event = create_event_features(
        target_datetime,
        segment_id,
        events,
    )

    hour = target_datetime.hour
    day = target_datetime.dayofweek
    month = target_datetime.month

    features = {
        "segment_id": segment_id,

        "free_flow_speed": segment["free_flow_speed"],

        "hour_sin": np.sin(
            2 * np.pi * hour / 24
        ),

        "hour_cos": np.cos(
            2 * np.pi * hour / 24
        ),

        "day_of_week_sin": np.sin(
            2 * np.pi * day / 7
        ),

        "day_of_week_cos": np.cos(
            2 * np.pi * day / 7
        ),

        "month_sin": np.sin(
            2 * np.pi * month / 12
        ),

        "month_cos": np.cos(
            2 * np.pi * month / 12
        ),

        **calendar,
        **weather,

        "event_nearby": event["event_nearby"],
        "event_scale": event["event_scale"],
        "event_distance_km": event["event_distance_km"],
        "event_impact": event["event_impact"],
    }

    feature_frame = pd.DataFrame(
        [features]
    )[FEATURES]

    context = {
        "segment_name": segment["name"],
        "target_datetime": target_datetime,
        "free_flow_speed": segment["free_flow_speed"],
        "weather": weather,
        "weather_source": weather_source,
        "weather_error": weather_error,
        "calendar": calendar,
        "event": event,
    }

    return feature_frame, context


# ==========================================
# 8. PREDICTION
# ==========================================

def predict_date_based(
    segment_id,
    target_datetime,
    model=None,
):
    """Predict traffic speed ratio and estimated speed."""

    if model is None:

        if not MODEL_FILE.exists():
            raise FileNotFoundError(
                f"Date-based model not found: {MODEL_FILE}"
            )

        model = joblib.load(MODEL_FILE)

    features, context = build_prediction_input(
        segment_id,
        target_datetime,
    )

    predicted_ratio = float(
        model.predict(features)[0]
    )

    # Training target range: 0.20 to 1.05
    predicted_ratio = float(
        np.clip(predicted_ratio, 0.20, 1.05)
    )

    predicted_speed = (
        predicted_ratio
        * context["free_flow_speed"]
    )

    return {
        "predicted_speed": predicted_speed,
        "predicted_speed_ratio": predicted_ratio,
        **context,
    }
