"""Shared 16-road simulation profiles anchored to pilot corridors and live snapshots."""

from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
ROADS_FILE = BASE_DIR / "data" / "duration_monitoring_roads.csv"
SNAPSHOT_FILE = BASE_DIR / "data" / "traffic_snapshots.csv"

# Explicit simulation priors for all 16 monitored roads.
# Pilot roads keep their calibrated coefficients; the 11 expanded roads are
# anchored to comparable pilot archetypes with documented corridor rationales.
ROAD_SIMULATION_PRIORS = {
    "djunjunan": {
        "archetype": "pilot_toll_arterial",
        "fallback_free_flow": 43.0,
        "st_morning_peak": 0.27,
        "st_evening_peak": 0.33,
        "st_weekend_peak": 0.08,
        "dt_morning_peak": 0.22,
        "dt_evening_peak": 0.29,
        "dt_weekend_peak": 0.09,
        "dt_holiday_tourism": 0.12,
        "rationale": "Pilot road: Pasteur toll gateway with heavy weekday commuter peaks.",
    },
    "buahbatu": {
        "archetype": "pilot_urban_commercial",
        "fallback_free_flow": 33.0,
        "st_morning_peak": 0.25,
        "st_evening_peak": 0.31,
        "st_weekend_peak": 0.12,
        "dt_morning_peak": 0.23,
        "dt_evening_peak": 0.28,
        "dt_weekend_peak": 0.12,
        "dt_holiday_tourism": 0.08,
        "rationale": "Pilot road: South Bandung urban commercial and residential corridor.",
    },
    "setiabudi": {
        "archetype": "pilot_tourism_campus",
        "fallback_free_flow": 36.0,
        "st_morning_peak": 0.23,
        "st_evening_peak": 0.27,
        "st_weekend_peak": 0.24,
        "dt_morning_peak": 0.20,
        "dt_evening_peak": 0.24,
        "dt_weekend_peak": 0.19,
        "dt_holiday_tourism": 0.25,
        "rationale": "Pilot road: North Bandung campus and Lembang tourism gateway.",
    },
    "amir_machmud": {
        "archetype": "pilot_industrial_commuter",
        "fallback_free_flow": 40.0,
        "st_morning_peak": 0.25,
        "st_evening_peak": 0.32,
        "st_weekend_peak": 0.09,
        "dt_morning_peak": 0.24,
        "dt_evening_peak": 0.29,
        "dt_weekend_peak": 0.08,
        "dt_holiday_tourism": 0.10,
        "rationale": "Pilot road: Cimahi-Bandung main east-west industrial commuter spine.",
    },
    "cibiru": {
        "archetype": "pilot_east_campus_gateway",
        "fallback_free_flow": 35.0,
        "st_morning_peak": 0.28,
        "st_evening_peak": 0.30,
        "st_weekend_peak": 0.10,
        "dt_morning_peak": 0.26,
        "dt_evening_peak": 0.28,
        "dt_weekend_peak": 0.08,
        "dt_holiday_tourism": 0.09,
        "rationale": "Pilot road: East Bandung transit and university gateway.",
    },
    "soekarno_hatta_kopo": {
        "archetype": "proxy_djunjunan_trunk",
        "fallback_free_flow": 62.0,
        "st_morning_peak": 0.26,
        "st_evening_peak": 0.32,
        "st_weekend_peak": 0.09,
        "dt_morning_peak": 0.22,
        "dt_evening_peak": 0.28,
        "dt_weekend_peak": 0.09,
        "dt_holiday_tourism": 0.10,
        "rationale": "High-capacity south trunk bypass modeled after Djunjunan commuter dynamics.",
    },
    "ir_djuanda": {
        "archetype": "proxy_setiabudi_urban_leisure",
        "fallback_free_flow": 28.0,
        "st_morning_peak": 0.22,
        "st_evening_peak": 0.26,
        "st_weekend_peak": 0.22,
        "dt_morning_peak": 0.19,
        "dt_evening_peak": 0.23,
        "dt_weekend_peak": 0.18,
        "dt_holiday_tourism": 0.23,
        "rationale": "Dago urban/leisure corridor combining weekday traffic with weekend tourism.",
    },
    "kolonel_masturi": {
        "archetype": "proxy_setiabudi_upland",
        "fallback_free_flow": 33.0,
        "st_morning_peak": 0.19,
        "st_evening_peak": 0.22,
        "st_weekend_peak": 0.21,
        "dt_morning_peak": 0.17,
        "dt_evening_peak": 0.20,
        "dt_weekend_peak": 0.18,
        "dt_holiday_tourism": 0.22,
        "rationale": "Cimahi-Lembang upland route with elevated weekend recreational flow.",
    },
    "kerkof": {
        "archetype": "proxy_amir_machmud_feeder",
        "fallback_free_flow": 30.0,
        "st_morning_peak": 0.23,
        "st_evening_peak": 0.29,
        "st_weekend_peak": 0.08,
        "dt_morning_peak": 0.21,
        "dt_evening_peak": 0.26,
        "dt_weekend_peak": 0.08,
        "dt_holiday_tourism": 0.08,
        "rationale": "Cimahi urban commuter feeder linked to Amir Machmud.",
    },
    "tol_padalarang": {
        "archetype": "proxy_djunjunan_motorway",
        "fallback_free_flow": 76.0,
        "st_morning_peak": 0.20,
        "st_evening_peak": 0.25,
        "st_weekend_peak": 0.14,
        "dt_morning_peak": 0.18,
        "dt_evening_peak": 0.23,
        "dt_weekend_peak": 0.14,
        "dt_holiday_tourism": 0.18,
        "rationale": "Padaleunyi inter-city motorway with commuter and holiday weekend surges.",
    },
    "ciparay_kertasari": {
        "archetype": "proxy_buahbatu_periurban",
        "fallback_free_flow": 30.0,
        "st_morning_peak": 0.16,
        "st_evening_peak": 0.19,
        "st_weekend_peak": 0.12,
        "dt_morning_peak": 0.15,
        "dt_evening_peak": 0.18,
        "dt_weekend_peak": 0.11,
        "dt_holiday_tourism": 0.11,
        "rationale": "Southern Kabupaten Bandung peri-urban connector with moderate peaks.",
    },
    "banjaran_pangalengan": {
        "archetype": "proxy_setiabudi_south_tourism",
        "fallback_free_flow": 33.0,
        "st_morning_peak": 0.18,
        "st_evening_peak": 0.21,
        "st_weekend_peak": 0.20,
        "dt_morning_peak": 0.17,
        "dt_evening_peak": 0.20,
        "dt_weekend_peak": 0.18,
        "dt_holiday_tourism": 0.21,
        "rationale": "South Bandung arterial serving commuters and Pangalengan weekend tourism.",
    },
    "cicalengka": {
        "archetype": "proxy_amir_machmud_east_trunk",
        "fallback_free_flow": 51.0,
        "st_morning_peak": 0.24,
        "st_evening_peak": 0.30,
        "st_weekend_peak": 0.09,
        "dt_morning_peak": 0.22,
        "dt_evening_peak": 0.28,
        "dt_weekend_peak": 0.09,
        "dt_holiday_tourism": 0.11,
        "rationale": "Eastern industrial and inter-city trunk corridor in Cimanggung.",
    },
    "jatinangor": {
        "archetype": "proxy_cibiru_university",
        "fallback_free_flow": 36.0,
        "st_morning_peak": 0.27,
        "st_evening_peak": 0.29,
        "st_weekend_peak": 0.11,
        "dt_morning_peak": 0.25,
        "dt_evening_peak": 0.27,
        "dt_weekend_peak": 0.10,
        "dt_holiday_tourism": 0.10,
        "rationale": "Jatinangor university corridor modeled after Cibiru campus rush patterns.",
    },
    "bandung_sumedang": {
        "archetype": "proxy_cibiru_interregency",
        "fallback_free_flow": 37.0,
        "st_morning_peak": 0.23,
        "st_evening_peak": 0.27,
        "st_weekend_peak": 0.12,
        "dt_morning_peak": 0.21,
        "dt_evening_peak": 0.25,
        "dt_weekend_peak": 0.12,
        "dt_holiday_tourism": 0.14,
        "rationale": "Tanjungsari inter-regency trunk connecting Bandung and Sumedang.",
    },
    "pamulihan": {
        "archetype": "proxy_buahbatu_regional",
        "fallback_free_flow": 33.0,
        "st_morning_peak": 0.15,
        "st_evening_peak": 0.18,
        "st_weekend_peak": 0.10,
        "dt_morning_peak": 0.14,
        "dt_evening_peak": 0.17,
        "dt_weekend_peak": 0.10,
        "dt_holiday_tourism": 0.12,
        "rationale": "Pamulihan regional primary road with lower baseline congestion intensity.",
    },
}


def load_empirical_free_flow_speeds(snapshot_path=SNAPSHOT_FILE):
    """Compute median valid free-flow speed per road from live snapshots."""
    speeds = {
        seg_id: float(prior["fallback_free_flow"])
        for seg_id, prior in ROAD_SIMULATION_PRIORS.items()
    }
    path = Path(snapshot_path)
    if not path.exists():
        return speeds

    df = pd.read_csv(path)
    if "segment_id" not in df.columns or "free_flow_speed" not in df.columns:
        return speeds

    for seg_id in speeds:
        rows = df[df["segment_id"] == seg_id]
        if "traffic_status" in rows.columns:
            rows = rows[rows["traffic_status"] == "success"]
        vals = pd.to_numeric(rows["free_flow_speed"], errors="coerce").dropna()
        vals = vals[vals > 0]
        if not vals.empty:
            speeds[seg_id] = float(vals.median())
    return speeds


def build_16_road_profiles(roads_path=ROADS_FILE, snapshot_path=SNAPSHOT_FILE):
    """Combine active 16-road metadata, empirical free-flow speeds, and priors."""
    roads_df = pd.read_csv(roads_path, encoding="utf-8-sig", dtype={"segment_id": str})
    active_df = roads_df[roads_df["active"].astype(str).str.lower().isin(["true", "1", "yes"])]
    empirical_ff = load_empirical_free_flow_speeds(snapshot_path)

    profiles = {}
    for _, row in active_df.iterrows():
        seg_id = str(row["segment_id"]).strip()
        if seg_id not in ROAD_SIMULATION_PRIORS:
            raise ValueError(f"Missing simulation prior for active segment: {seg_id}")
        prior = ROAD_SIMULATION_PRIORS[seg_id]
        profiles[seg_id] = {
            "name": str(row["segment_name"]).strip(),
            "admin_region": str(row.get("admin_region", "")).strip(),
            "latitude": float(row["latitude"]),
            "longitude": float(row["longitude"]),
            "free_flow_speed": empirical_ff[seg_id],
            **prior,
        }
    return profiles
