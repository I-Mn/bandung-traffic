
import os
import csv
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import requests
from dotenv import load_dotenv

# Load configuration
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("TOMTOM_API_KEY")

# Initial test location
SEGMENT_ID = "pasteur_test"
LATITUDE = -6.900412
LONGITUDE = 107.602363

OUTPUT_DIR = BASE_DIR / "data"
OUTPUT_FILE = OUTPUT_DIR / "traffic_observations.csv"

JAKARTA = ZoneInfo("Asia/Jakarta")


def get_traffic():
    url = (
        "https://api.tomtom.com/traffic/services/4/"
        "flowSegmentData/absolute/10/json"
    )

    response = requests.get(
        url,
        params={
            "key": API_KEY,
            "point": f"{LATITUDE},{LONGITUDE}",
        },
        timeout=20,
    )

    response.raise_for_status()
    return response.json()["flowSegmentData"]


def get_weather():
    url = "https://api.open-meteo.com/v1/forecast"

    response = requests.get(
        url,
        params={
            "latitude": LATITUDE,
            "longitude": LONGITUDE,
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
    return response.json()["current"]


def collect():
    if not API_KEY:
        raise RuntimeError("TOMTOM_API_KEY is missing from .env")

    print("Collecting traffic data...")

    # Retrieve API responses
    traffic = get_traffic()
    weather = get_weather()

    # Record collection time
    collected_at = datetime.now(JAKARTA).isoformat(
        timespec="seconds"
    )

    # Combine both sources
    record = {
        "collected_at": collected_at,
        "segment_id": SEGMENT_ID,
        "latitude": LATITUDE,
        "longitude": LONGITUDE,

        "current_speed": traffic.get("currentSpeed"),
        "free_flow_speed": traffic.get("freeFlowSpeed"),
        "current_travel_time": traffic.get("currentTravelTime"),
        "free_flow_travel_time": traffic.get("freeFlowTravelTime"),
        "confidence": traffic.get("confidence"),
        "road_closure": traffic.get("roadClosure"),

        "weather_time": weather.get("time"),
        "temperature": weather.get("temperature_2m"),
        "humidity": weather.get("relative_humidity_2m"),
        "precipitation": weather.get("precipitation"),
        "rain": weather.get("rain"),
        "wind_speed": weather.get("wind_speed_10m"),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Append data instead of overwriting previous observations
    file_exists = OUTPUT_FILE.exists()
    write_header = not file_exists or OUTPUT_FILE.stat().st_size == 0

    with open(
        OUTPUT_FILE,
        "a",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=record.keys(),
        )

        if write_header:
            writer.writeheader()

        writer.writerow(record)

    print("\nSUCCESS: Snapshot saved!")
    print("Collection time:", collected_at)
    print("Current speed:", record["current_speed"], "km/h")
    print("Temperature:", record["temperature"], "°C")
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    try:
        collect()
    except (requests.RequestException, KeyError, RuntimeError) as error:
        print("\nCOLLECTION FAILED:", error)
