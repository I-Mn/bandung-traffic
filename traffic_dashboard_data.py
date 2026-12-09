"""Data loading and status helpers for the public traffic dashboard."""

from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


TIMEZONE = ZoneInfo("Asia/Jakarta")
FRESHNESS_LIMIT_MINUTES = 30
CONGESTION_ENTRY_RATIO = 0.80
CONGESTION_RECOVERY_RATIO = 0.85
MAX_CONGESTION_GAP_MINUTES = 20

ORIGINAL_MODEL_ROAD_IDS = frozenset({
    "djunjunan",
    "buahbatu",
    "setiabudi",
    "amir_machmud",
    "cibiru",
})

from scripts.road_profiles_16 import ROAD_SIMULATION_PRIORS

EXPANDED_MODEL_ROAD_IDS = frozenset(ROAD_SIMULATION_PRIORS.keys())

# Keep monitoring coverage separate from model coverage.
# Short-term and date-based models use versioned 16-road artifacts;
# experimental duration remains restricted to the 5 pilot roads.
MODEL_SUPPORTED_ROAD_IDS = {
    "short_term": EXPANDED_MODEL_ROAD_IDS,
    "date_based": EXPANDED_MODEL_ROAD_IDS,
    "duration": ORIGINAL_MODEL_ROAD_IDS,
}

ROAD_STATUS_LABELS = {
    "normal": "Lancar",
    "moderate": "Padat",
    "severe": "Macet",
    "unavailable": "Tidak tersedia",
}


def load_road_catalog(path):
    """Load active, validated roads and retain their administrative metadata."""
    from scripts.collect_traffic_expanded import load_segments

    road_path = Path(path)
    segments = load_segments(road_path)
    metadata = pd.read_csv(road_path, encoding="utf-8-sig", dtype={"segment_id": str})
    metadata_by_id = metadata.set_index("segment_id").to_dict(orient="index")

    catalog = []
    for segment in segments:
        details = metadata_by_id[segment["segment_id"]]
        catalog.append({
            **segment,
            "admin_region": _optional_text(details.get("admin_region")),
            "osm_highway": _optional_text(details.get("osm_highway")),
            "tomtom_frc": _optional_text(details.get("tomtom_frc")),
            "source": _optional_text(details.get("source")),
        })
    return catalog


def selectable_road_ids(roads):
    """Return stable IDs suitable for all road selectors."""
    return [road["segment_id"] for road in roads]


def is_model_supported(segment_id, model_type):
    if model_type not in MODEL_SUPPORTED_ROAD_IDS:
        raise ValueError(f"Unknown model type: {model_type}")
    return segment_id in MODEL_SUPPORTED_ROAD_IDS[model_type]


def classify_traffic(ratio):
    if ratio is None or not np.isfinite(float(ratio)):
        return "unavailable", ROAD_STATUS_LABELS["unavailable"]
    ratio = float(ratio)
    if ratio < 0.60:
        return "severe", ROAD_STATUS_LABELS["severe"]
    if ratio < CONGESTION_RECOVERY_RATIO:
        return "moderate", ROAD_STATUS_LABELS["moderate"]
    return "normal", ROAD_STATUS_LABELS["normal"]


def _optional_text(value):
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def _finite_number(value):
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(numeric) or not np.isfinite(float(numeric)):
        return None
    return float(numeric)


def _local_now(value=None):
    timestamp = pd.Timestamp.now(tz=TIMEZONE) if value is None else pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize(TIMEZONE)
    return timestamp.tz_convert(TIMEZONE)


def _weather_values(row):
    values = {
        "temperature": _finite_number(row.get("temperature")),
        "humidity": _finite_number(row.get("humidity")),
        "precipitation": _finite_number(row.get("precipitation")),
        "rain": _finite_number(row.get("rain")),
        "wind": _finite_number(row.get("wind_speed")),
    }
    if any(values[key] is None for key in ("temperature", "humidity", "precipitation", "wind")):
        return None
    return values


def build_current_observations(history, roads, now=None):
    """Choose the latest valid traffic/weather records for every monitored road."""
    required = {
        "segment_id",
        "collected_at",
        "traffic_status",
        "weather_status",
        "current_speed",
        "free_flow_speed",
    }
    missing = sorted(required - set(history.columns))
    if missing:
        raise ValueError(f"Snapshot data is missing columns: {', '.join(missing)}")

    current_time = _local_now(now)
    data = history.copy()
    data["collected_at"] = pd.to_datetime(
        data["collected_at"], utc=True, errors="coerce"
    )
    data = data.dropna(subset=["collected_at"])
    data["_traffic_status"] = data["traffic_status"].fillna("").astype(str).str.lower()
    data["_weather_status"] = data["weather_status"].fillna("").astype(str).str.lower()

    observations = {}
    for road in roads:
        segment_id = road["segment_id"]
        rows = data[data["segment_id"].astype(str) == segment_id].sort_values(
            "collected_at", kind="stable"
        )
        attempts = rows
        latest_attempt = attempts.iloc[-1] if not attempts.empty else None

        speed = pd.to_numeric(rows["current_speed"], errors="coerce")
        free_flow = pd.to_numeric(rows["free_flow_speed"], errors="coerce")
        valid_traffic = rows[
            (rows["_traffic_status"] == "success")
            & speed.notna()
            & free_flow.notna()
            & (speed >= 0)
            & (free_flow > 0)
        ].copy()

        latest_traffic = valid_traffic.iloc[-1] if not valid_traffic.empty else None
        if latest_traffic is None:
            traffic_age_minutes = None
            traffic_freshness = "unavailable"
            latest_speed = None
            latest_free_flow = None
            speed_ratio = None
            last_success_at = None
        else:
            latest_speed = _finite_number(latest_traffic["current_speed"])
            latest_free_flow = _finite_number(latest_traffic["free_flow_speed"])
            speed_ratio = latest_speed / latest_free_flow
            last_success_at = latest_traffic["collected_at"]
            traffic_age_minutes = max(
                0.0,
                (current_time - last_success_at.tz_convert(TIMEZONE)).total_seconds() / 60,
            )
            traffic_freshness = (
                "fresh"
                if traffic_age_minutes <= FRESHNESS_LIMIT_MINUTES
                else "stale"
            )

        valid_weather_rows = rows[rows["_weather_status"] == "success"]
        weather_record = None
        for _, candidate in valid_weather_rows.iloc[::-1].iterrows():
            values = _weather_values(candidate)
            if values is not None:
                weather_record = (candidate, values)
                break

        if weather_record is None:
            weather_values = {
                "temperature": None,
                "humidity": None,
                "precipitation": None,
                "rain": None,
                "wind": None,
            }
            weather_ok = False
            weather_timestamp = None
        else:
            weather_row, weather_values = weather_record
            weather_ok = True
            weather_timestamp = weather_row["collected_at"]

        latest_attempt_status = (
            str(latest_attempt["_traffic_status"])
            if latest_attempt is not None
            else "unavailable"
        )
        latest_attempt_error = (
            _optional_text(latest_attempt.get("traffic_error"))
            if latest_attempt is not None
            else None
        )
        latest_attempt_failed = (
            latest_attempt is not None
            and latest_attempt_status != "success"
        )
        latest_attempt_unusable = (
            latest_attempt is not None
            and (
                latest_traffic is None
                or latest_attempt.name != latest_traffic.name
            )
        )
        condition_key, condition_label = classify_traffic(speed_ratio)

        observations[segment_id] = {
            **road,
            "traffic_ok": latest_traffic is not None,
            "traffic_freshness": traffic_freshness,
            "traffic_age_minutes": traffic_age_minutes,
            "speed": latest_speed,
            "free_flow": latest_free_flow,
            "speed_ratio": speed_ratio,
            "condition_key": condition_key,
            "condition_label": condition_label,
            "last_success_at": last_success_at,
            "last_attempt_at": (
                latest_attempt["collected_at"]
                if latest_attempt is not None
                else None
            ),
            "last_attempt_status": latest_attempt_status,
            "last_attempt_error": latest_attempt_error,
            "latest_attempt_failed": latest_attempt_failed,
            "latest_attempt_unusable": latest_attempt_unusable,
            "weather_ok": weather_ok,
            "weather_timestamp": weather_timestamp,
            **weather_values,
        }
    return observations


def get_duration_history(history, segment_id, observation):
    """Return only successful traffic rows, preserving valid prior observations."""
    required = {
        "segment_id",
        "collected_at",
        "traffic_status",
        "current_speed",
        "free_flow_speed",
    }
    missing = sorted(required - set(history.columns))
    if missing:
        raise ValueError(f"Snapshot data is missing columns: {', '.join(missing)}")

    data = history[history["segment_id"].astype(str) == segment_id].copy()
    data["collected_at"] = pd.to_datetime(
        data["collected_at"], utc=True, errors="coerce"
    )
    data["current_speed"] = pd.to_numeric(data["current_speed"], errors="coerce")
    data["free_flow_speed"] = pd.to_numeric(data["free_flow_speed"], errors="coerce")
    data = data[
        (data["traffic_status"].fillna("").astype(str).str.lower() == "success")
        & data["collected_at"].notna()
        & data["current_speed"].notna()
        & data["free_flow_speed"].gt(0)
    ].sort_values("collected_at", kind="stable").reset_index(drop=True)
    if observation.get("last_success_at") is not None:
        data = data[data["collected_at"] <= observation["last_success_at"]]
    if data.empty:
        return data

    data["speed_ratio"] = data["current_speed"] / data["free_flow_speed"]
    if observation.get("weather_ok"):
        latest_index = data.index[-1]
        data.loc[latest_index, "weather_status"] = "success"
        for column, key in (
            ("temperature", "temperature"),
            ("humidity", "humidity"),
            ("precipitation", "precipitation"),
            ("rain", "rain"),
            ("wind_speed", "wind"),
        ):
            data.loc[latest_index, column] = observation[key]
    return data


def summarize_observed_congestion(history, segment_id, now=None):
    """Describe an observable active episode without making an ML prediction."""
    required = {
        "segment_id",
        "collected_at",
        "traffic_status",
        "current_speed",
        "free_flow_speed",
    }
    missing = sorted(required - set(history.columns))
    if missing:
        raise ValueError(f"Snapshot data is missing columns: {', '.join(missing)}")

    data = history[history["segment_id"].astype(str) == segment_id].copy()
    data["collected_at"] = pd.to_datetime(
        data["collected_at"], utc=True, errors="coerce"
    )
    data["current_speed"] = pd.to_numeric(data["current_speed"], errors="coerce")
    data["free_flow_speed"] = pd.to_numeric(data["free_flow_speed"], errors="coerce")
    data = data[
        (data["traffic_status"].fillna("").astype(str).str.lower() == "success")
        & data["collected_at"].notna()
        & data["current_speed"].notna()
        & data["free_flow_speed"].gt(0)
    ].sort_values("collected_at", kind="stable").reset_index(drop=True)
    if data.empty:
        return {"status": "unavailable", "elapsed_minutes": None, "start_time": None}

    data["speed_ratio"] = data["current_speed"] / data["free_flow_speed"]
    latest = data.iloc[-1]
    latest_time = latest["collected_at"].tz_convert(TIMEZONE)
    age = max(0.0, (_local_now(now) - latest_time).total_seconds() / 60)
    if age > FRESHNESS_LIMIT_MINUTES:
        return {"status": "stale", "elapsed_minutes": None, "start_time": None}
    if latest["speed_ratio"] >= CONGESTION_RECOVERY_RATIO:
        return {"status": "not_congested", "elapsed_minutes": None, "start_time": None}

    recovered_indices = data.index[
        data["speed_ratio"] >= CONGESTION_RECOVERY_RATIO
    ].tolist()
    last_recovery_index = recovered_indices[-1] if recovered_indices else None
    if last_recovery_index is None:
        active = data
    else:
        active = data.loc[last_recovery_index + 1:]
    entries = active[active["speed_ratio"] <= CONGESTION_ENTRY_RATIO]
    if entries.empty:
        return {"status": "unconfirmed", "elapsed_minutes": None, "start_time": None}

    start_time = entries.iloc[0]["collected_at"]
    episode = active[active["collected_at"] >= start_time]
    gaps = episode["collected_at"].diff().dt.total_seconds().div(60)
    if (gaps.dropna() > MAX_CONGESTION_GAP_MINUTES).any():
        return {
            "status": "interrupted",
            "elapsed_minutes": None,
            "start_time": start_time,
        }

    elapsed = max(
        0.0,
        (latest_time - start_time.tz_convert(TIMEZONE)).total_seconds() / 60,
    )
    return {
        "status": "active",
        "elapsed_minutes": elapsed,
        "start_time": start_time,
    }


def observation_timeline(history, segment_id, limit=12):
    """Return recent successful speed-ratio observations for a road chart."""
    required = {"segment_id", "collected_at", "traffic_status", "current_speed", "free_flow_speed"}
    missing = sorted(required - set(history.columns))
    if missing:
        raise ValueError(f"Snapshot data is missing columns: {', '.join(missing)}")
    data = history[history["segment_id"].astype(str) == segment_id].copy()
    data["collected_at"] = pd.to_datetime(data["collected_at"], utc=True, errors="coerce")
    data["current_speed"] = pd.to_numeric(data["current_speed"], errors="coerce")
    data["free_flow_speed"] = pd.to_numeric(data["free_flow_speed"], errors="coerce")
    data = data[
        (data["traffic_status"].fillna("").astype(str).str.lower() == "success")
        & data["collected_at"].notna()
        & data["current_speed"].notna()
        & data["free_flow_speed"].gt(0)
    ].sort_values("collected_at", kind="stable").tail(limit)
    if data.empty:
        return pd.DataFrame(columns=["Waktu", "Rasio kecepatan"])
    data["Rasio kecepatan"] = data["current_speed"] / data["free_flow_speed"]
    data["Waktu"] = data["collected_at"].dt.tz_convert(TIMEZONE).dt.strftime("%H:%M")
    return data[["Waktu", "Rasio kecepatan"]].set_index("Waktu")
