
import os
import csv
import uuid
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("TOMTOM_API_KEY")

DATA_DIR = BASE_DIR / "data"
OUTPUT_FILE = DATA_DIR / "traffic_snapshots.csv"

JAKARTA = ZoneInfo("Asia/Jakarta")

TOMTOM_URL = (
    "https://api.tomtom.com/traffic/services/4/"
    "flowSegmentData/absolute/10/json"
)

WEATHER_URL = "https://api.open-meteo.com/v1/forecast"


# ==========================================
# 2. ROAD SEGMENTS
# ==========================================

SEGMENTS = [
    {
        "id": "djunjunan",
        "name": "Dr. Djunjunan",
        "latitude": -6.892643,
        "longitude": 107.585073,
    },
    {
        "id": "buahbatu",
        "name": "Buah Batu",
        "latitude": -6.95793,
        "longitude": 107.63960,
    },
    {
        "id": "setiabudi",
        "name": "Dr. Setiabudi",
        "latitude": -6.87078,
        "longitude": 107.59362,
    },
    {
        "id": "amir_machmud",
        "name": "Amir Machmud",
        "latitude": -6.87724,
        "longitude": 107.548151,
    },
    {
        "id": "cibiru",
        "name": "Jalan Cibiru",
        "latitude": -6.934598,
        "longitude": 107.719654,
    },
]


# ==========================================
# 3. CSV SCHEMA
# ==========================================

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


# ==========================================
# 4. HTTP SESSION WITH RETRIES
# ==========================================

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


# ==========================================
# 5. HELPER FUNCTIONS
# ==========================================

def get_ratio(numerator, denominator):
    if numerator is None or denominator in (None, 0):
        return None

    return round(numerator / denominator, 4)


def get_error_status(error):
    response = getattr(error, "response", None)

    if response is not None:
        return f"HTTP {response.status_code}"

    return type(error).__name__


# ==========================================
# 6. TOMTOM TRAFFIC COLLECTION
# ==========================================

def collect_traffic(session, segment, record):

    try:
        response = session.get(
            TOMTOM_URL,
            params={
                "key": API_KEY,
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

            "speed_ratio": get_ratio(
                current_speed, free_flow_speed
            ),

            "current_travel_time": current_time,
            "free_flow_travel_time": free_flow_time,

            "travel_time_ratio": get_ratio(
                current_time, free_flow_time
            ),

            "confidence": traffic.get("confidence"),
            "road_closure": traffic.get("roadClosure"),
        })

        return True

    except (requests.RequestException, ValueError) as error:

        record["traffic_status"] = "error"
        record["traffic_error"] = get_error_status(error)

        return False


# ==========================================
# 7. OPEN-METEO WEATHER COLLECTION
# ==========================================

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

    except (requests.RequestException, ValueError) as error:

        record["weather_status"] = "error"
        record["weather_error"] = get_error_status(error)

        return False


# ==========================================
# 8. SAVE OBSERVATIONS
# ==========================================

def save_records(records):

    if not records:
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    write_header = (
        not OUTPUT_FILE.exists()
        or OUTPUT_FILE.stat().st_size == 0
    )

    with open(
        OUTPUT_FILE,
        "a",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=COLUMNS,
        )

        if write_header:
            writer.writeheader()

        writer.writerows(records)


# ==========================================
# 9. MAIN COLLECTION
# ==========================================

def main():

    if not API_KEY:
        raise RuntimeError(
            "TOMTOM_API_KEY not found in .env"
        )

    batch_id = str(uuid.uuid4())

    batch_started_at = datetime.now(
        JAKARTA
    ).isoformat(timespec="seconds")

    records = []

    traffic_success = 0
    weather_success = 0

    print("================================")
    print("TRAFFIC DATA COLLECTION")
    print("================================")
    print("Batch ID:", batch_id)
    print("Started:", batch_started_at)

    with create_session() as session:

        for segment in SEGMENTS:

            collected_at = datetime.now(
                JAKARTA
            ).isoformat(timespec="seconds")

            print(f"\nCollecting: {segment['name']}")

            record = {
                "batch_id": batch_id,
                "batch_started_at": batch_started_at,
                "collected_at": collected_at,

                "segment_id": segment["id"],
                "segment_name": segment["name"],
                "latitude": segment["latitude"],
                "longitude": segment["longitude"],
            }

            traffic_ok = collect_traffic(
                session, segment, record
            )

            weather_ok = collect_weather(
                session, segment, record
            )

            traffic_success += int(traffic_ok)
            weather_success += int(weather_ok)

            records.append(record)

            print(
                "Traffic:",
                record.get("current_speed", "Unavailable"),
                "km/h |",
                record.get("traffic_status")
            )

            print(
                "Weather:",
                record.get("temperature", "Unavailable"),
                "°C |",
                record.get("weather_status")
            )

    save_records(records)

    print("\n================================")
    print("COLLECTION SUMMARY")
    print("================================")

    print(
        f"Traffic: {traffic_success}/{len(SEGMENTS)}"
    )

    print(
        f"Weather: {weather_success}/{len(SEGMENTS)}"
    )

    print("Rows saved:", len(records))
    print("Output:", OUTPUT_FILE)
    print("\nCOLLECTION COMPLETED")


if __name__ == "__main__":
    main()
