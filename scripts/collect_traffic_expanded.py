"""Staged 16-road collector; this script does not invoke any ML models."""

import csv
import math
import os
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

if __package__:
    from scripts.traffic_geometry import (
        GEOMETRY_FILE,
        save_missing_road_geometry,
    )
else:
    from traffic_geometry import GEOMETRY_FILE, save_missing_road_geometry

try:
    from supabase_sync import is_supabase_configured, upsert_snapshots_to_supabase
except ImportError:
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from supabase_sync import is_supabase_configured, upsert_snapshots_to_supabase


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
SEGMENTS_FILE = DATA_DIR / "duration_monitoring_roads.csv"
OUTPUT_FILE = DATA_DIR / "traffic_snapshots.csv"

JAKARTA = ZoneInfo("Asia/Jakarta")

TOMTOM_URL = (
    "https://api.tomtom.com/traffic/services/4/"
    "flowSegmentData/absolute/10/json"
)
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

REQUIRED_FIELDS = [
    "segment_id",
    "segment_name",
    "latitude",
    "longitude",
    "active",
]

COLUMNS = [
    "batch_id",
    "batch_started_at",
    "collected_at",
    "segment_id",
    "segment_name",
    "latitude",
    "longitude",
    "traffic_status",
    "traffic_error",
    "tomtom_http_status",
    "tomtom_response_date",
    "tomtom_tracking_id",
    "frc",
    "openlr",
    "current_speed",
    "free_flow_speed",
    "speed_ratio",
    "current_travel_time",
    "free_flow_travel_time",
    "travel_time_ratio",
    "confidence",
    "road_closure",
    "weather_status",
    "weather_error",
    "weather_grid_latitude",
    "weather_grid_longitude",
    "weather_time",
    "weather_interval_seconds",
    "temperature",
    "humidity",
    "precipitation",
    "rain",
    "wind_speed",
]


def _parse_active(value, row_number):
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise ValueError(
        f"Invalid active value on row {row_number}: {value!r}. "
        "Use true/false, yes/no, or 1/0."
    )


def _parse_coordinate(value, field, row_number):
    try:
        coordinate = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Invalid {field} on row {row_number}: {value!r}; expected a number."
        ) from error

    if not math.isfinite(coordinate):
        raise ValueError(
            f"Invalid {field} on row {row_number}: coordinate must be finite."
        )

    lower, upper = (-90.0, 90.0) if field == "latitude" else (-180.0, 180.0)
    if not lower <= coordinate <= upper:
        raise ValueError(
            f"Invalid {field} on row {row_number}: {coordinate} is outside "
            f"the range [{lower}, {upper}]."
        )
    return coordinate


def load_segments(path=SEGMENTS_FILE):
    """Load and validate active road locations from the monitoring CSV."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Monitoring roads configuration not found: {config_path}"
        )

    try:
        with config_path.open(
            "r", newline="", encoding="utf-8-sig"
        ) as file:
            reader = csv.DictReader(file)
            headers = reader.fieldnames or []
            missing_headers = [
                field for field in REQUIRED_FIELDS
                if field not in headers
            ]
            if missing_headers:
                raise ValueError(
                    "Monitoring roads configuration is missing required "
                    f"columns: {', '.join(missing_headers)}."
                )
            source_rows = list(reader)
    except csv.Error as error:
        raise ValueError(
            f"Could not parse monitoring roads configuration {config_path}: {error}"
        ) from error

    active_segments = []
    seen_ids = set()

    for row_number, row in enumerate(source_rows, start=2):
        if None in row:
            raise ValueError(
                f"Malformed monitoring roads configuration on row {row_number}: "
                "more values than columns."
            )

        values = {
            field: str(row.get(field) or "").strip()
            for field in REQUIRED_FIELDS
        }
        for field in REQUIRED_FIELDS:
            if not values[field]:
                raise ValueError(
                    f"Missing required value '{field}' on row {row_number}."
                )

        segment_id = values["segment_id"]
        if segment_id in seen_ids:
            raise ValueError(
                f"Duplicate segment_id {segment_id!r} on row {row_number}."
            )
        seen_ids.add(segment_id)

        is_active = _parse_active(values["active"], row_number)
        latitude = _parse_coordinate(
            values["latitude"], "latitude", row_number
        )
        longitude = _parse_coordinate(
            values["longitude"], "longitude", row_number
        )

        if is_active:
            active_segments.append({
                "segment_id": segment_id,
                "segment_name": values["segment_name"],
                "latitude": latitude,
                "longitude": longitude,
            })

    if not active_segments:
        raise ValueError(
            f"No active monitoring roads were found in {config_path}."
        )

    return active_segments


def create_session():
    retry = Retry(
        total=2,
        connect=2,
        read=2,
        backoff_factor=1,
        status_forcelist=[500, 502, 503, 504],
        allowed_methods=frozenset(["GET"]),
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session = requests.Session()
    session.mount("https://", adapter)
    session.headers.update({
        "User-Agent": "ProbstatTrafficResearch/1.0"
    })
    return session


def get_ratio(numerator, denominator):
    if numerator is None or denominator in (None, 0):
        return None
    return round(numerator / denominator, 4)


def get_error_status(error):
    response = getattr(error, "response", None)
    if response is not None:
        return f"HTTP {response.status_code}"
    return type(error).__name__


def collect_traffic(session, segment, record):
    try:
        response = session.get(
            TOMTOM_URL,
            params={
                "key": os.getenv("TOMTOM_API_KEY"),
                "point": (
                    f"{segment['latitude']},"
                    f"{segment['longitude']}"
                ),
                "unit": "kmph",
                "openLr": "true",
            },
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
        traffic = payload.get("flowSegmentData")
        if not traffic:
            raise ValueError("Missing flowSegmentData")

        current_speed = traffic.get("currentSpeed")
        free_flow_speed = traffic.get("freeFlowSpeed")
        current_time = traffic.get("currentTravelTime")
        free_flow_time = traffic.get("freeFlowTravelTime")

        record.update({
            "traffic_status": "success",
            "tomtom_http_status": response.status_code,
            "tomtom_response_date": response.headers.get("Date"),
            "tomtom_tracking_id": response.headers.get("Tracking-ID"),
            "frc": traffic.get("frc"),
            "openlr": traffic.get("openlr"),
            "current_speed": current_speed,
            "free_flow_speed": free_flow_speed,
            "speed_ratio": get_ratio(current_speed, free_flow_speed),
            "current_travel_time": current_time,
            "free_flow_travel_time": free_flow_time,
            "travel_time_ratio": get_ratio(current_time, free_flow_time),
            "confidence": traffic.get("confidence"),
            "road_closure": traffic.get("roadClosure"),
        })
        try:
            geometry_saved = save_missing_road_geometry(
                segment_id=segment["segment_id"],
                segment_name=segment["segment_name"],
                flow_segment_data=traffic,
                observed_at=record.get("collected_at"),
                path=GEOMETRY_FILE,
            )
            if geometry_saved is None:
                print(
                    f"Warning: TomTom response did not include usable road "
                    f"geometry for {segment['segment_id']}."
                )
        except (OSError, TypeError, ValueError) as error:
            print(
                f"Warning: could not store TomTom road geometry for "
                f"{segment['segment_id']}: {error}"
            )
        return True
    except (
        requests.RequestException,
        ValueError,
        TypeError,
        AttributeError,
        KeyError,
    ) as error:
        record["traffic_status"] = "error"
        record["traffic_error"] = get_error_status(error)
        return False


def collect_weather(session, segment, record):
    try:
        response = session.get(
            WEATHER_URL,
            params={
                "latitude": segment["latitude"],
                "longitude": segment["longitude"],
                "current": (
                    "temperature_2m,"
                    "relative_humidity_2m,"
                    "precipitation,"
                    "rain,"
                    "wind_speed_10m"
                ),
                "timezone": "Asia/Jakarta",
            },
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
        weather = payload.get("current")
        if not weather:
            raise ValueError("Missing current weather data")

        record.update({
            "weather_status": "success",
            "weather_grid_latitude": payload.get("latitude"),
            "weather_grid_longitude": payload.get("longitude"),
            "weather_time": weather.get("time"),
            "weather_interval_seconds": weather.get("interval"),
            "temperature": weather.get("temperature_2m"),
            "humidity": weather.get("relative_humidity_2m"),
            "precipitation": weather.get("precipitation"),
            "rain": weather.get("rain"),
            "wind_speed": weather.get("wind_speed_10m"),
        })
        return True
    except (
        requests.RequestException,
        ValueError,
        TypeError,
        AttributeError,
        KeyError,
    ) as error:
        record["weather_status"] = "error"
        record["weather_error"] = get_error_status(error)
        return False


def collect_batch(session, segments, batch_id, batch_started_at):
    """Collect one independent snapshot row per active road."""
    records = []
    traffic_success = 0
    weather_success = 0

    for segment in segments:
        collected_at = datetime.now(JAKARTA).isoformat(timespec="seconds")
        record = {
            "batch_id": batch_id,
            "batch_started_at": batch_started_at,
            "collected_at": collected_at,
            "segment_id": segment["segment_id"],
            "segment_name": segment["segment_name"],
            "latitude": segment["latitude"],
            "longitude": segment["longitude"],
        }

        traffic_ok = collect_traffic(session, segment, record)
        weather_ok = collect_weather(session, segment, record)
        traffic_success += int(traffic_ok)
        weather_success += int(weather_ok)
        records.append(record)

        print(
            f"{segment['segment_name']} | traffic: "
            f"{record.get('traffic_status')}; weather: "
            f"{record.get('weather_status')}"
        )

    summary = {
        "configured_active_roads": len(segments),
        "traffic_success": traffic_success,
        "traffic_failed": len(segments) - traffic_success,
        "weather_success": weather_success,
        "weather_failed": len(segments) - weather_success,
        "rows_appended": len(records),
    }
    return records, summary


def save_records(records):
    """Append records to the existing snapshot CSV without replacing it."""
    if not records:
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    write_header = not OUTPUT_FILE.exists() or OUTPUT_FILE.stat().st_size == 0

    with OUTPUT_FILE.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerows(records)


def main():
    segments = load_segments()
    load_dotenv(BASE_DIR / ".env")
    if not os.getenv("TOMTOM_API_KEY"):
        raise RuntimeError("TOMTOM_API_KEY not found in .env")

    batch_id = str(uuid.uuid4())
    batch_started_at = datetime.now(JAKARTA).isoformat(timespec="seconds")
    print("================================")
    print("EXPANDED TRAFFIC DATA COLLECTION")
    print("================================")
    print("Batch ID:", batch_id)
    print("Collection started:", batch_started_at)

    with create_session() as session:
        records, summary = collect_batch(
            session, segments, batch_id, batch_started_at
        )

    save_records(records)
    if is_supabase_configured():
        ok, synced_count, sync_msg = upsert_snapshots_to_supabase(records)
        print("Supabase sync:", sync_msg)
    collection_finished_at = datetime.now(JAKARTA).isoformat(
        timespec="seconds"
    )

    print("\n================================")
    print("COLLECTION SUMMARY")
    print("================================")
    print("Configured active roads:", summary["configured_active_roads"])
    print("Successful TomTom observations:", summary["traffic_success"])
    print("Failed TomTom observations:", summary["traffic_failed"])
    print("Successful weather observations:", summary["weather_success"])
    print("Failed weather observations:", summary["weather_failed"])
    print("Rows appended:", summary["rows_appended"])
    print("Batch ID:", batch_id)
    print("Collection started:", batch_started_at)
    print("Collection finished:", collection_finished_at)
    print("Output:", OUTPUT_FILE)
    print("\nCOLLECTION COMPLETED")


if __name__ == "__main__":
    main()
