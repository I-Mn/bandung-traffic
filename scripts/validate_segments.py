
import os
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import requests
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")
API_KEY = os.getenv("TOMTOM_API_KEY")

OUTPUT_FILE = BASE_DIR / "data" / "segment_validation.json"

TOMTOM_URL = (
    "https://api.tomtom.com/traffic/services/4/"
    "flowSegmentData/absolute/10/json"
)

JAKARTA = ZoneInfo("Asia/Jakarta")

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


def inspect_segment(session, segment):
    response = session.get(
        TOMTOM_URL,
        params={
            "key": API_KEY,
            "point": (
                f"{segment['latitude']},"
                f"{segment['longitude']}"
            ),
            "openLr": "true",
        },
        timeout=20,
    )

    response.raise_for_status()

    flow = response.json()["flowSegmentData"]

    coordinates = (
        flow.get("coordinates", {}).get("coordinate", [])
    )

    result = {
        "segment_id": segment["id"],
        "segment_name": segment["name"],
        "requested_point": {
            "latitude": segment["latitude"],
            "longitude": segment["longitude"],
        },
        "frc": flow.get("frc"),
        "openlr": flow.get("openlr"),
        "current_speed": flow.get("currentSpeed"),
        "free_flow_speed": flow.get("freeFlowSpeed"),
        "confidence": flow.get("confidence"),
        "matched_coordinates": coordinates,
    }

    return result


def main():
    if not API_KEY:
        raise RuntimeError("TomTom API key missing!")

    results = []

    with requests.Session() as session:
        for segment in SEGMENTS:
            print(f"\nInspecting {segment['name']}...")

            try:
                result = inspect_segment(session, segment)
                results.append(result)

                points = result["matched_coordinates"]

                print("SUCCESS")
                print("Road class:", result["frc"])
                print("Geometry points:", len(points))
                print("OpenLR available:", bool(result["openlr"]))

                if points:
                    print("First coordinate:", points[0])
                    print("Last coordinate:", points[-1])
                else:
                    print("WARNING: No road geometry returned.")

            except (requests.RequestException, KeyError, ValueError) as error:
                print("FAILED:", error)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    output = {
        "validated_at": datetime.now(JAKARTA).isoformat(),
        "results": results,
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\nValidation completed.")
    print("Successful:", len(results), "/", len(SEGMENTS))
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
