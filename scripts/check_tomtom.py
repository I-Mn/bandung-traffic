
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

# Explicitly locate .env beside this Python file
env_file = Path(__file__).resolve().parent / ".env"
load_dotenv(env_file, override=True)

api_key = os.getenv("TOMTOM_API_KEY", "").strip()

print("=== TOMTOM DIAGNOSTICS ===")
print("ENV file exists:", env_file.is_file())
print("API key loaded:", bool(api_key))
print("API key length:", len(api_key))

if not api_key:
    print("\nERROR: No API key loaded.")
    raise SystemExit(1)

if "paste_your" in api_key.lower() or "your_api_key" in api_key.lower():
    print("\nERROR: You are still using the placeholder key.")
    raise SystemExit(1)


# Test 1: General TomTom API key validation
map_url = (
    "https://api.tomtom.com/maps/orbis/display/"
    "raster/tile/0/0/0"
)

try:
    response = requests.get(
        map_url,
        params={
            "apiVersion": 2,
            "style": "street-light",
            "key": api_key,
        },
        timeout=20,
    )

    print("\n--- MAP API TEST ---")
    print("HTTP status:", response.status_code)
    print("Content type:", response.headers.get("Content-Type"))

except requests.RequestException as error:
    print("Map API connection error:", type(error).__name__)


# Test 2: Traffic Flow API
traffic_url = (
    "https://api.tomtom.com/traffic/services/4/"
    "flowSegmentData/absolute/10/json"
)

try:
    response = requests.get(
        traffic_url,
        params={
            "key": api_key,
            "point": "-6.900412,107.602363",
        },
        timeout=20,
    )

    print("\n--- TRAFFIC FLOW TEST ---")
    print("HTTP status:", response.status_code)

    if response.status_code == 200:
        data = response.json()
        segment = data.get("flowSegmentData", {})
        print("Current speed:", segment.get("currentSpeed"))
        print("Free flow speed:", segment.get("freeFlowSpeed"))
        print("Confidence:", segment.get("confidence"))
    else:
        try:
            print("Error:", response.json())
        except ValueError:
            print("Error response unavailable.")

except requests.RequestException as error:
    print("Traffic API connection error:", type(error).__name__)

print("\n=== DIAGNOSTICS COMPLETED ===")
