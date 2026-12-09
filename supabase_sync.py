"""Lightweight Supabase PostgREST sync for live traffic_snapshots."""

import math
import os
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = BASE_DIR / "data" / "traffic_snapshots.csv"
TABLE_NAME = "traffic_snapshots"

SNAPSHOT_COLUMNS = [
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

INT_COLUMNS = {"tomtom_http_status", "weather_interval_seconds"}


def get_supabase_config():
    """Return (url, key) if configured in environment/.env, else (None, None)."""
    load_dotenv(BASE_DIR / ".env")
    url = (os.getenv("SUPABASE_URL") or "").strip().rstrip("/")
    key = (os.getenv("SUPABASE_KEY") or "").strip()
    if not url or not key or "your-project-id" in url or "your_supabase" in key:
        return None, None
    return url, key


def build_supabase_headers(key, extra=None):
    """Build PostgREST headers; new sb_* keys are not JWTs so omit Authorization Bearer."""
    headers = {"apikey": key}
    if not key.startswith("sb_"):
        headers["Authorization"] = f"Bearer {key}"
    if extra:
        headers.update(extra)
    return headers


def is_supabase_configured():
    url, key = get_supabase_config()
    return bool(url and key)


def _clean_value(key, val):
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    if pd.isna(val):
        return None
    if key in INT_COLUMNS:
        try:
            return int(float(val))
        except (TypeError, ValueError):
            return None
    if key == "road_closure":
        if isinstance(val, bool):
            return val
        s = str(val).strip().lower()
        if s in {"true", "1", "yes"}:
            return True
        if s in {"false", "0", "no"}:
            return False
        return None
    return val


def sanitize_records_for_supabase(records):
    """Normalize dict rows so JSON serialization never fails on NaN/types."""
    cleaned = []
    for row in records:
        item = {}
        for col in SNAPSHOT_COLUMNS:
            item[col] = _clean_value(col, row.get(col))
        if item.get("segment_id") and item.get("collected_at"):
            cleaned.append(item)
    return cleaned


def upsert_snapshots_to_supabase(records, timeout=15):
    """Upsert snapshot rows into Supabase PostgREST. Returns (ok, count, message)."""
    url, key = get_supabase_config()
    if not url or not key:
        return False, 0, "Supabase belum dikonfigurasi."

    payload = sanitize_records_for_supabase(records)
    if not payload:
        return True, 0, "Tidak ada baris valid untuk diunggah."

    endpoint = f"{url}/rest/v1/{TABLE_NAME}?on_conflict=segment_id,collected_at"
    headers = build_supabase_headers(
        key,
        {
            "Content-Type": "application/json",
            "Prefer": "resolution=merge-duplicates,return=minimal",
        },
    )

    total_uploaded = 0
    chunk_size = 200
    try:
        for i in range(0, len(payload), chunk_size):
            chunk = payload[i : i + chunk_size]
            resp = requests.post(endpoint, json=chunk, headers=headers, timeout=timeout)
            resp.raise_for_status()
            total_uploaded += len(chunk)
        return True, total_uploaded, f"Tersinkron ke Supabase ({total_uploaded} baris)."
    except requests.RequestException as err:
        return False, total_uploaded, f"Gagal sync Supabase: {err}"


def fetch_snapshots_from_supabase(limit=10000, timeout=15):
    """Fetch recent snapshots from Supabase ordered ascending by collected_at."""
    url, key = get_supabase_config()
    if not url or not key:
        return None, "Supabase belum dikonfigurasi."

    endpoint = f"{url}/rest/v1/{TABLE_NAME}"
    headers = build_supabase_headers(key, {"Accept": "application/json"})
    params = {
        "select": ",".join(SNAPSHOT_COLUMNS),
        "order": "collected_at.desc",
        "limit": str(limit),
    }

    try:
        resp = requests.get(endpoint, headers=headers, params=params, timeout=timeout)
        resp.raise_for_status()
        rows = resp.json()
        if not rows:
            return pd.DataFrame(columns=SNAPSHOT_COLUMNS), "Supabase kosong (0 baris)."
        df = pd.DataFrame(rows)
        for col in SNAPSHOT_COLUMNS:
            if col not in df.columns:
                df[col] = None
        df = df[SNAPSHOT_COLUMNS].sort_values("collected_at", kind="stable").reset_index(drop=True)
        return df, f"Supabase aktif ({len(df):,} baris)."
    except (requests.RequestException, ValueError) as err:
        return None, f"Fallback ke CSV lokal ({err})."


def load_snapshots_with_cloud_sync(local_csv=DEFAULT_CSV):
    """Load snapshots from Supabase when available, mirroring to local CSV."""
    csv_path = Path(local_csv)
    local_df = None
    if csv_path.exists():
        try:
            local_df = pd.read_csv(csv_path)
        except Exception:
            local_df = None

    cloud_df, status_msg = fetch_snapshots_from_supabase()
    if cloud_df is not None and not cloud_df.empty:
        if local_df is not None and not local_df.empty:
            combined = pd.concat([local_df, cloud_df], ignore_index=True)
            combined = (
                combined.drop_duplicates(subset=["segment_id", "collected_at"], keep="last")
                .sort_values("collected_at", kind="stable")
                .reset_index(drop=True)
            )
        else:
            combined = cloud_df

        csv_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(csv_path, index=False)
        return combined, "supabase", status_msg

    if local_df is not None:
        return local_df, "local_csv", status_msg

    return pd.DataFrame(columns=SNAPSHOT_COLUMNS), "unavailable", status_msg


def backfill_local_csv_to_supabase(local_csv=DEFAULT_CSV):
    """Upload existing local CSV rows into Supabase (idempotent upsert)."""
    csv_path = Path(local_csv)
    if not csv_path.exists():
        return False, 0, "File CSV lokal tidak ditemukan."
    df = pd.read_csv(csv_path)
    if df.empty:
        return True, 0, "CSV lokal kosong."
    return upsert_snapshots_to_supabase(df.to_dict(orient="records"))
