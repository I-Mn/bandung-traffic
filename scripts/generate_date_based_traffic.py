
"""
Date-Based Synthetic Traffic Dataset Generator.

Period: January 2026 - December 2027
Sampling: Hourly
Segments: 5
Target: Traffic speed ratio

All generated traffic, weather, and event observations
are synthetic. Official holiday dates are loaded from
indonesia_holidays.csv.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

HOLIDAY_FILE = DATA_DIR / "indonesia_holidays.csv"
SCHOOL_FILE = DATA_DIR / "school_holidays.csv"

OUTPUT_FILE = DATA_DIR / "synthetic_date_training.csv"
EVENT_OUTPUT = DATA_DIR / "synthetic_local_events.csv"
CLIMATE_OUTPUT = DATA_DIR / "date_weather_climatology.csv"
METADATA_FILE = DATA_DIR / "synthetic_date_metadata.json"

RANDOM_SEED = 20261208

START_DATE = "2026-01-01"
END_DATE = "2027-12-31"

TIMEZONE = "Asia/Jakarta"


# ==========================================
# 2. ROAD CONFIGURATION
# ==========================================

SEGMENTS = {

    "djunjunan": {
        "name": "Dr. Djunjunan",
        "latitude": -6.892643,
        "longitude": 107.585073,
        "free_flow_speed": 43,
        "morning_peak": 0.22,
        "evening_peak": 0.29,
        "weekend_peak": 0.09,
        "holiday_tourism": 0.12,
    },

    "buahbatu": {
        "name": "Buah Batu",
        "latitude": -6.95793,
        "longitude": 107.63960,
        "free_flow_speed": 33,
        "morning_peak": 0.23,
        "evening_peak": 0.28,
        "weekend_peak": 0.12,
        "holiday_tourism": 0.08,
    },

    "setiabudi": {
        "name": "Dr. Setiabudi",
        "latitude": -6.87078,
        "longitude": 107.59362,
        "free_flow_speed": 36,
        "morning_peak": 0.20,
        "evening_peak": 0.24,
        "weekend_peak": 0.19,
        "holiday_tourism": 0.25,
    },

    "amir_machmud": {
        "name": "Amir Machmud",
        "latitude": -6.87724,
        "longitude": 107.548151,
        "free_flow_speed": 40,
        "morning_peak": 0.24,
        "evening_peak": 0.29,
        "weekend_peak": 0.08,
        "holiday_tourism": 0.10,
    },

    "cibiru": {
        "name": "Jalan Cibiru",
        "latitude": -6.934598,
        "longitude": 107.719654,
        "free_flow_speed": 35,
        "morning_peak": 0.26,
        "evening_peak": 0.28,
        "weekend_peak": 0.08,
        "holiday_tourism": 0.09,
    },
}


# ==========================================
# 3. LOAD OFFICIAL HOLIDAYS
# ==========================================

def load_holidays():

    if not HOLIDAY_FILE.exists():
        raise FileNotFoundError(
            f"Holiday file not found: {HOLIDAY_FILE}"
        )

    df = pd.read_csv(HOLIDAY_FILE)

    required = [
        "date",
        "calendar_type",
        "name",
        "verification_status",
    ]

    for column in required:
        if column not in df.columns:
            raise ValueError(
                f"Missing holiday column: {column}"
            )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    ).dt.date

    if df["date"].isna().any():
        raise ValueError(
            "Invalid holiday dates found."
        )

    if not df["calendar_type"].isin([
        "national_holiday",
        "joint_leave",
    ]).all():
        raise ValueError(
            "Unexpected calendar_type found."
        )

    return df


def create_calendar_features(timestamps, holidays):

    dates = timestamps.date

    national_dates = set(
        holidays.loc[
            holidays["calendar_type"] == "national_holiday",
            "date"
        ]
    )

    joint_dates = set(
        holidays.loc[
            holidays["calendar_type"] == "joint_leave",
            "date"
        ]
    )

    all_official_days = (
        national_dates | joint_dates
    )

    is_national = np.array([
        day in national_dates for day in dates
    ], dtype=int)

    is_joint = np.array([
        day in joint_dates for day in dates
    ], dtype=int)

    is_weekend = (
        timestamps.dayofweek >= 5
    ).astype(int)

    before_holiday = np.array([
        (pd.Timestamp(day).date() +
         pd.Timedelta(days=1)) in all_official_days
        for day in dates
    ], dtype=int)

    after_holiday = np.array([
        (pd.Timestamp(day).date() -
         pd.Timedelta(days=1)) in all_official_days
        for day in dates
    ], dtype=int)

    # Weekend near an official holiday or joint leave
    long_weekend = np.array([
        is_weekend[i] == 1
        and any(
            (
                pd.Timestamp(day)
                + pd.Timedelta(days=offset)
            ).date() in all_official_days
            for offset in [-2, -1, 1, 2]
        )
        for i, day in enumerate(dates)
    ], dtype=int)

    return {
        "is_weekend": is_weekend,
        "is_national_holiday": is_national,
        "is_joint_leave": is_joint,
        "is_pre_holiday": before_holiday,
        "is_post_holiday": after_holiday,
        "is_long_weekend": long_weekend,
    }


# ==========================================
# 4. SYNTHETIC WEATHER
# ==========================================

def generate_weather(rng, timestamps):

    n = len(timestamps)

    hours = (
        timestamps.hour
        + timestamps.minute / 60
    )

    months = timestamps.month

    # Seasonal temperature pattern
    seasonal_temperature = (
        23.5
        + 0.7 * np.sin(
            2 * np.pi * (months - 7) / 12
        )
    )

    daily_temperature = (
        2.3 * np.sin(
            2 * np.pi * (hours - 8) / 24
        )
    )

    temperature = (
        seasonal_temperature
        + daily_temperature
        + rng.normal(0, 0.8, n)
    )

    # Simplified monthly rainfall probability.
    monthly_rain_probability = {
        1: 0.35,
        2: 0.34,
        3: 0.28,
        4: 0.22,
        5: 0.17,
        6: 0.12,
        7: 0.10,
        8: 0.10,
        9: 0.14,
        10: 0.22,
        11: 0.31,
        12: 0.36,
    }

    base_probability = np.array([
        monthly_rain_probability[int(month)]
        for month in months
    ])

    rain_probability = np.clip(
        base_probability
        + rng.normal(0, 0.025, n),
        0.03,
        0.70,
    )

    # Temporally persistent rainfall episodes
    rain = np.zeros(n, dtype=int)

    for i in range(n):

        if i > 0 and rain[i - 1]:
            probability = min(
                0.78,
                rain_probability[i] + 0.40
            )
        else:
            probability = rain_probability[i]

        rain[i] = int(
            rng.random() < probability
        )

    precipitation = np.zeros(n)

    precipitation[rain == 1] = rng.gamma(
        shape=1.5,
        scale=1.0,
        size=(rain == 1).sum(),
    )

    humidity = np.clip(
        77
        - (temperature - 23.5) * 2
        + rain * 12
        + rng.normal(0, 4, n),
        45,
        100,
    )

    wind_speed = np.clip(
        rng.gamma(2, 1.1, n),
        0.2,
        12,
    )

    return pd.DataFrame({
        "temperature": temperature,
        "humidity": humidity,
        "precipitation": precipitation,
        "rain_probability": rain_probability * 100,
        "wind_speed": wind_speed,
    })


# ==========================================
# 5. SYNTHETIC LOCAL EVENTS
# ==========================================

def haversine_km(lat1, lon1, lat2, lon2):

    radius = 6371.0

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    return 2 * radius * np.arcsin(
        np.sqrt(a)
    )


def generate_synthetic_events(rng):

    events = []

    start = pd.Timestamp(
        START_DATE,
        tz=TIMEZONE
    )

    end = pd.Timestamp(
        END_DATE,
        tz=TIMEZONE
    )

    months = pd.date_range(
        start,
        end,
        freq="MS"
    )

    event_number = 0

    for month in months:

        # Average of approximately two simulated events/month
        count = rng.poisson(1.8)

        for _ in range(count):

            event_number += 1

            day = int(
                rng.integers(
                    1,
                    month.days_in_month + 1
                )
            )

            hour = int(
                rng.integers(9, 20)
            )

            start_time = (
                month.replace(day=day, hour=hour)
            )

            duration = int(
                rng.integers(2, 7)
            )

            end_time = (
                start_time
                + pd.Timedelta(hours=duration)
            )

            segment_id = rng.choice(
                list(SEGMENTS.keys())
            )

            profile = SEGMENTS[segment_id]

            # Venue is located close to a road, but
            # not necessarily directly on its center.
            latitude = (
                profile["latitude"]
                + rng.normal(0, 0.018)
            )

            longitude = (
                profile["longitude"]
                + rng.normal(0, 0.018)
            )

            scale = int(
                rng.choice(
                    [1, 2, 3],
                    p=[0.50, 0.35, 0.15]
                )
            )

            events.append({
                "event_id": f"SYN-{event_number:04d}",
                "event_name": "Simulated Local Event",
                "start_datetime": start_time.isoformat(),
                "end_datetime": end_time.isoformat(),
                "latitude": latitude,
                "longitude": longitude,
                "scale": scale,
                "segment_reference": segment_id,
                "is_synthetic": True,
            })

    return pd.DataFrame(events)


def create_event_features(
    timestamps,
    segment_id,
    events,
):

    n = len(timestamps)

    nearby = np.zeros(n, dtype=int)
    scale = np.zeros(n, dtype=float)
    distance = np.full(n, 15.0)
    impact = np.zeros(n, dtype=float)

    profile = SEGMENTS[segment_id]

    for _, event in events.iterrows():

        event_start = pd.Timestamp(
            event["start_datetime"]
        )

        event_end = pd.Timestamp(
            event["end_datetime"]
        )

        active = (
            (timestamps >= event_start)
            & (timestamps < event_end)
        )

        if not active.any():
            continue

        event_distance = haversine_km(
            profile["latitude"],
            profile["longitude"],
            event["latitude"],
            event["longitude"],
        )

        # Only events within 10 km are relevant
        if event_distance > 10:
            continue

        event_scale = float(event["scale"])

        nearby[active] = 1

        scale[active] = np.maximum(
            scale[active],
            event_scale,
        )

        distance[active] = np.minimum(
            distance[active],
            event_distance,
        )

        event_impact = (
            event_scale
            * np.exp(-event_distance / 4)
        )

        impact[active] = np.maximum(
            impact[active],
            event_impact,
        )

    return pd.DataFrame({
        "event_nearby": nearby,
        "event_scale": scale,
        "event_distance_km": distance,
        "event_impact": impact,
    })


# ==========================================
# 6. SYNTHETIC TRAFFIC
# ==========================================

def gaussian_peak(hours, center, width):

    return np.exp(
        -0.5 * ((hours - center) / width) ** 2
    )


def generate_traffic(
    rng,
    timestamps,
    calendar,
    weather,
    event_features,
    profile,
):

    n = len(timestamps)

    hours = (
        timestamps.hour
        + timestamps.minute / 60
    )

    morning = gaussian_peak(
        hours, 7.5, 1.4
    )

    evening = gaussian_peak(
        hours, 17.5, 1.6
    )

    midday = gaussian_peak(
        hours, 13.0, 3.0
    )

    weekend = calendar["is_weekend"]

    national = calendar[
        "is_national_holiday"
    ]

    joint = calendar[
        "is_joint_leave"
    ]

    non_working = (
        (weekend == 1)
        | (national == 1)
        | (joint == 1)
    )

    working = (non_working == 0).astype(int)

    # Commuter congestion
    commute = working * (
        profile["morning_peak"] * morning
        + profile["evening_peak"] * evening
    )

    # Weekend and holiday tourism effects
    weekend_traffic = (
        weekend
        * profile["weekend_peak"]
        * midday
    )

    holiday_traffic = (
        (national | joint)
        * profile["holiday_tourism"]
        * midday
    )

    # Additional travel around long weekends
    long_weekend_effect = (
        calendar["is_long_weekend"]
        * profile["holiday_tourism"]
        * 0.20
        * midday
    )

    # Rain effect
    rain_effect = np.minimum(
        0.12,
        weather["precipitation"].to_numpy() * 0.025,
    )

    # Event effect, limited to nearby roads
    event_effect = np.minimum(
        0.18,
        event_features["event_impact"].to_numpy()
        * 0.06,
    )

    # Autocorrelated random variation
    random_effect = np.zeros(n)

    state = 0.0

    for i in range(n):

        state = (
            0.76 * state
            + rng.normal(0, 0.025)
        )

        random_effect[i] = state

    speed_ratio = (
        0.99
        - commute
        - weekend_traffic
        - holiday_traffic
        - long_weekend_effect
        - rain_effect
        - event_effect
        + random_effect
    )

    return np.clip(
        speed_ratio,
        0.20,
        1.05,
    )


# ==========================================
# 7. MAIN DATA GENERATOR
# ==========================================

def main():

    print("================================")
    print("DATE-BASED TRAFFIC GENERATOR")
    print("================================")

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load verified calendar entries
    holidays = load_holidays()

    print(
        "Official calendar entries:",
        len(holidays)
    )

    # Hourly timeline
    timestamps = pd.date_range(
        start=f"{START_DATE} 00:00",
        end=f"{END_DATE} 23:00",
        freq="h",
        tz=TIMEZONE,
    )

    print(
        "Total timestamps:",
        len(timestamps)
    )

    # Calendar features
    calendar = create_calendar_features(
        timestamps,
        holidays,
    )

    # Synthetic weather
    print("\nGenerating weather...")

    weather = generate_weather(
        rng,
        timestamps,
    )

    # Simulated events
    print("\nGenerating synthetic events...")

    events = generate_synthetic_events(
        rng
    )

    events.to_csv(
        EVENT_OUTPUT,
        index=False,
    )

    print(
        "Simulated events:",
        len(events)
    )

    # Generate traffic for each road
    frames = []

    for segment_id, profile in SEGMENTS.items():

        print(
            "Generating:",
            profile["name"]
        )

        event_features = create_event_features(
            timestamps,
            segment_id,
            events,
        )

        speed_ratio = generate_traffic(
            rng,
            timestamps,
            calendar,
            weather,
            event_features,
            profile,
        )

        features = pd.DataFrame({

            "timestamp": timestamps,

            "is_synthetic": True,

            "segment_id": segment_id,
            "segment_name": profile["name"],

            "free_flow_speed": profile["free_flow_speed"],

            "hour": timestamps.hour,

            "hour_sin": np.sin(
                2 * np.pi * timestamps.hour / 24
            ),

            "hour_cos": np.cos(
                2 * np.pi * timestamps.hour / 24
            ),

            "day_of_week": timestamps.dayofweek,

            "day_of_week_sin": np.sin(
                2 * np.pi * timestamps.dayofweek / 7
            ),

            "day_of_week_cos": np.cos(
                2 * np.pi * timestamps.dayofweek / 7
            ),

            "month": timestamps.month,

            "month_sin": np.sin(
                2 * np.pi * timestamps.month / 12
            ),

            "month_cos": np.cos(
                2 * np.pi * timestamps.month / 12
            ),

            **calendar,

            **weather.to_dict(orient="list"),

            **event_features.to_dict(orient="list"),

            "target_speed_ratio": speed_ratio,

        })

        features["target_speed"] = (
            features["target_speed_ratio"]
            * features["free_flow_speed"]
        )

        frames.append(features)

    # Combine all segments
    dataset = pd.concat(
        frames,
        ignore_index=True,
    )

    dataset = dataset.sort_values(
        ["timestamp", "segment_id"]
    ).reset_index(drop=True)

    # Save main dataset
    dataset.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # Weather climatology for dates beyond
    # actual weather forecast availability.
    climate = (
        dataset.groupby("month")[
            [
                "temperature",
                "humidity",
                "precipitation",
                "rain_probability",
                "wind_speed",
            ]
        ]
        .mean()
        .reset_index()
    )

    climate.to_csv(
        CLIMATE_OUTPUT,
        index=False,
    )

    # Metadata
    metadata = {
        "dataset_type": "synthetic",
        "random_seed": RANDOM_SEED,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "timezone": TIMEZONE,
        "sampling_interval": "1 hour",

        "segments": len(SEGMENTS),
        "timestamps": len(timestamps),
        "total_observations": len(dataset),

        "holiday_records": len(holidays),
        "synthetic_event_records": len(events),

        "target": "target_speed_ratio",

        "weather_type": "synthetic",
        "event_type": "synthetic",

        "school_holidays_included": False,

        "limitations": [
            "Traffic observations are simulated.",
            "Weather observations are simulated.",
            "Local event scenarios are simulated.",
            "Holiday dates are loaded from the official calendar file.",
            "Model performance does not establish real-world forecasting accuracy."
        ],
    }

    with open(
        METADATA_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
        )

    # Summary
    print("\n================================")
    print("GENERATION COMPLETED")
    print("================================")

    print(
        "Total observations:",
        len(dataset)
    )

    print(
        "Road segments:",
        dataset["segment_id"].nunique()
    )

    print(
        "Synthetic events:",
        len(events)
    )

    print("\nObservations per road:")

    print(
        dataset.groupby("segment_id").size()
    )

    print("\nHoliday observations:")

    print(
        dataset.groupby(
            "is_national_holiday"
        ).size()
    )

    print("\nJoint leave observations:")

    print(
        dataset.groupby(
            "is_joint_leave"
        ).size()
    )

    print("\nEvent observations:")

    print(
        dataset.groupby(
            "event_nearby"
        ).size()
    )

    print("\nTarget speed ratio statistics:")

    print(
        dataset["target_speed_ratio"].describe()
    )

    print("\nSaved files:")
    print(OUTPUT_FILE)
    print(EVENT_OUTPUT)
    print(CLIMATE_OUTPUT)
    print(METADATA_FILE)


if __name__ == "__main__":
    main()
