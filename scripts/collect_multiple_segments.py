
import os
import csv
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import requests
from dotenv import load_dotenv


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("TOMTOM_API_KEY")

DATA_DIR = BASE_DIR / "data"
OUTPUT_FILE = DATA_DIR / "traffic_pilot_observations.csv"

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
# 3. HELPER FUNCTIONS
# ==========================================

def calculate_ratio(numerator, denominator):
    if numerator is None or not denominator:
        return None

    return round(numerator / denominator, 4)


def get_traffic(segment):
    response = requests.get(
        TOMTOM_URL,
        params={
            "key": API_KEY,
            "point": (
                f"{segment['latitude']},"
                f"{segment['longitude']}"
            ),
        },
        timeout=20,
    )

    response.raise_for_status()

    data = response.json()

    if "flowSegmentData" not in data:
        raise ValueError("Missing flowSegmentData in response")

    return data["flowSegmentData"]


def get_weather(segment):
    response = requests.get(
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

    data = response.json()

    return {
        "current": data.get("current", {}),
        "latitude": data.get("latitude"),
        "longitude": data.get("longitude"),
    }


# ==========================================
# 4. COLLECT ONE ROAD SEGMENT
# ==========================================

def collect_segment(session, segment):
    print(f"\nTesting: {segment['name']}")

    # Traffic data
    traffic = get_traffic(segment)

    # Weather data
    weather_result = get_weather(segment)
    weather = weather_result["current"]

    # Calculate ratios
    speed_ratio = calculate_ratio(
        traffic.get("currentSpeed"),
        traffic.get("freeFlowSpeed"),
    )

    travel_time_ratio = calculate_ratio(
        traffic.get("currentTravelTime"),
        traffic.get("freeFlowTravelTime"),
    )

    record = {
        "collected_at": datetime.now(JAKARTA).isoformat(
            timespec="seconds"
        ),

        "segment_id": segment["id"],
        "segment_name": segment["name"],
        "latitude": segment["latitude"],
        "longitude": segment["longitude"],

        "frc": traffic.get("frc"),
        "current_speed": traffic.get("currentSpeed"),
        "free_flow_speed": traffic.get("freeFlowSpeed"),
        "speed_ratio": speed_ratio,

        "current_travel_time": traffic.get("currentTravelTime"),
        "free_flow_travel_time": traffic.get("freeFlowTravelTime"),
        "travel_time_ratio": travel_time_ratio,

        "confidence": traffic.get("confidence"),
        "road_closure": traffic.get("roadClosure"),

        "weather_grid_latitude": weather_result["latitude"],
        "weather_grid_longitude": weather_result["longitude"],
        "weather_time": weather.get("time"),

        "temperature": weather.get("temperature_2m"),
        "humidity": weather.get("relative_humidity_2m"),
        "precipitation": weather.get("precipitation"),
        "rain": weather.get("rain"),
        "wind_speed": weather.get("wind_speed_10m"),
    }

    return record


# ==========================================
# 5. MAIN COLLECTION PROCESS
# ==========================================

def main():
    if not API_KEY:
        raise RuntimeError(
            "TOMTOM_API_KEY not found in .env"
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    failed_segments = []

    with requests.Session() as session:

        for segment in SEGMENTS:

            try:
                record = collect_segment(session, segment)

                records.append(record)

                print("SUCCESS")
                print(
                    f"Traffic: {record['current_speed']} km/h"
                )
                print(
                    f"Free flow: {record['free_flow_speed']} km/h"
                )
                print(
                    f"Speed ratio: {record['speed_ratio']}"
                )
                print(
                    f"Confidence: {record['confidence']}"
                )
                print(
                    f"Temperature: {record['temperature']} °C"
                )

            except (requests.RequestException, ValueError, KeyError) as error:

                failed_segments.append(segment["id"])

                print("FAILED:", error)

    # Save successful observations
    if records:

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
                fieldnames=records[0].keys(),
            )

            if write_header:
                writer.writeheader()

            writer.writerows(records)

    # Final report
    print("\n================================")
    print("COLLECTION SUMMARY")
    print("================================")

    print("Successful:", len(records))
    print("Failed:", len(failed_segments))

    if failed_segments:
        print("Failed segment IDs:", failed_segments)

    if records:
        print("Saved to:", OUTPUT_FILE)

    print("\nCOLLECTION COMPLETED")


if __name__ == "__main__":
    main()
