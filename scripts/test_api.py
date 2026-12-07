
import os
import requests
from dotenv import load_dotenv

# Load API key from .env
load_dotenv()

TOMTOM_API_KEY = os.getenv("TOMTOM_API_KEY")

# Sample road location: Jalan Pasteur - Dr. Djundjunan, Bandung
LATITUDE = -6.900412
LONGITUDE = 107.602363


def get_json(name, url, params):
    """Send an HTTP GET request and return JSON."""
    print(f"\nTesting {name}...")

    try:
        response = requests.get(url, params=params, timeout=20)
        response.raise_for_status()

        print(f"{name}: SUCCESS")
        return response.json()

    except requests.HTTPError:
        print(f"{name}: HTTP ERROR {response.status_code}")
        print(response.text[:500])

    except requests.RequestException as error:
        print(f"{name}: CONNECTION ERROR")
        print(error)

    except ValueError:
        print(f"{name}: Invalid JSON response")

    return None


def test_tomtom():
    if not TOMTOM_API_KEY:
        print("ERROR: TOMTOM_API_KEY not found in .env")
        return

    url = (
        "https://api.tomtom.com/traffic/services/4/"
        "flowSegmentData/absolute/10/json"
    )

    params = {
        "key": TOMTOM_API_KEY,
        "point": f"{LATITUDE},{LONGITUDE}",
    }

    data = get_json("TomTom Traffic API", url, params)

    if data:
        segment = data.get("flowSegmentData", data)

        print("\n--- TRAFFIC DATA ---")
        print("Current Speed:", segment.get("currentSpeed"), "km/h")
        print("Free Flow Speed:", segment.get("freeFlowSpeed"), "km/h")
        print("Current Travel Time:", segment.get("currentTravelTime"), "seconds")
        print("Free Flow Travel Time:", segment.get("freeFlowTravelTime"), "seconds")
        print("Confidence:", segment.get("confidence"))
        print("Road Closure:", segment.get("roadClosure"))


def test_open_meteo():
    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "current": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "precipitation,"
            "rain,"
            "wind_speed_10m"
        ),
        "hourly": (
            "temperature_2m,"
            "precipitation_probability,"
            "precipitation,"
            "rain,"
            "wind_speed_10m"
        ),
        "timezone": "Asia/Jakarta",
        "forecast_days": 1,
    }

    data = get_json("Open-Meteo API", url, params)

    if data:
        print("\n--- CURRENT WEATHER ---")
        print(data.get("current"))

        print("\n--- NEXT WEATHER FORECASTS ---")

        hourly = data.get("hourly", {})
        times = hourly.get("time", [])

        for i in range(min(4, len(times))):
            print({
                "time": times[i],
                "temperature": hourly["temperature_2m"][i],
                "rain_probability": hourly["precipitation_probability"][i],
                "precipitation": hourly["precipitation"][i],
            })


if __name__ == "__main__":
    print("=== BANDUNG TRAFFIC DATA API TEST ===")

    test_tomtom()
    test_open_meteo()

    print("\n=== TEST COMPLETED ===")
