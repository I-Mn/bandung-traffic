"""
Interactive Scenario Simulation Page - Bandung Raya Traffic Forecasting

Allows live presentation demonstrations of all three forecasting models under
controlled synthetic traffic, weather, and local-event scenarios without
calling external APIs or altering historical telemetry.
"""

import json
from datetime import date, time, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from congestion_duration_predictor import predict_remaining_duration
from date_forecaster import FEATURES as DATE_FEATURES, create_calendar_features, load_reference_data
from multi_horizon_predictor import predict_multi_horizon
from scripts.road_profiles_16 import build_16_road_profiles

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
GEOMETRY_FILE = DATA_DIR / "monitoring_road_geometry.geojson"

SHORT_TERM_MODEL_FILE = (
    MODEL_DIR / "traffic_multi_horizon_forecaster_16roads.joblib"
    if (MODEL_DIR / "traffic_multi_horizon_forecaster_16roads.joblib").exists()
    else MODEL_DIR / "traffic_multi_horizon_forecaster.joblib"
)
DATE_MODEL_FILE = (
    MODEL_DIR / "date_traffic_forecaster_16roads.joblib"
    if (MODEL_DIR / "date_traffic_forecaster_16roads.joblib").exists()
    else MODEL_DIR / "date_traffic_forecaster.joblib"
)
DURATION_MODEL_FILE = MODEL_DIR / "congestion_duration_forecaster.joblib"

TIMEZONE = ZoneInfo("Asia/Jakarta")
PILOT_DURATION_IDS = {"djunjunan", "buahbatu", "setiabudi", "amir_machmud", "cibiru"}

PRESETS = {
    "Hujan Deras + Jam Pulang Kerja (17:30 WIB)": {
        "segment_id": "djunjunan",
        "sim_date": date(2026, 12, 10),
        "sim_hour": 17,
        "sim_minute": 30,
        "speed_ratio": 0.38,
        "elapsed_minutes": 30,
        "temperature": 21.5,
        "humidity": 92.0,
        "precipitation": 14.0,
        "wind_speed": 16.0,
        "event_scale": 0,
        "event_distance_km": 15.0,
        "description": "Simulasi kemacetan sore hari disertai hujan deras pada koridor arteri utama.",
    },
    "Kemacetan Berkepanjangan 45 Menit (Koridor Perintis)": {
        "segment_id": "setiabudi",
        "sim_date": date(2026, 12, 10),
        "sim_hour": 16,
        "sim_minute": 45,
        "speed_ratio": 0.44,
        "elapsed_minutes": 45,
        "temperature": 23.0,
        "humidity": 85.0,
        "precipitation": 4.5,
        "wind_speed": 11.0,
        "event_scale": 1,
        "event_distance_km": 2.0,
        "description": "Simulasi episode kemacetan yang sudah berlangsung 45 menit untuk menguji estimasi sisa durasi.",
    },
    "Akhir Pekan + Event Wisata Skala Besar": {
        "segment_id": "buahbatu",
        "sim_date": date(2026, 12, 12),
        "sim_hour": 14,
        "sim_minute": 0,
        "speed_ratio": 0.56,
        "elapsed_minutes": 15,
        "temperature": 25.5,
        "humidity": 76.0,
        "precipitation": 0.5,
        "wind_speed": 9.0,
        "event_scale": 3,
        "event_distance_km": 0.8,
        "description": "Simulasi lonjakan arus wisata akhir pekan di dekat lokasi acara berskala besar.",
    },
    "Kondisi Lancar Normal (Baseline)": {
        "segment_id": "amir_machmud",
        "sim_date": date(2026, 12, 10),
        "sim_hour": 10,
        "sim_minute": 0,
        "speed_ratio": 0.94,
        "elapsed_minutes": 0,
        "temperature": 26.5,
        "humidity": 68.0,
        "precipitation": 0.0,
        "wind_speed": 8.0,
        "event_scale": 0,
        "event_distance_km": 15.0,
        "description": "Kondisi arus bebas sebagai pembanding perilaku model saat tidak terjadi kemacetan.",
    },
}


@st.cache_resource(show_spinner="Memuat model simulasi...")
def load_models():
    st_model = joblib.load(SHORT_TERM_MODEL_FILE) if SHORT_TERM_MODEL_FILE.exists() else None
    dt_model = joblib.load(DATE_MODEL_FILE) if DATE_MODEL_FILE.exists() else None
    dur_model = joblib.load(DURATION_MODEL_FILE) if DURATION_MODEL_FILE.exists() else None
    return st_model, dt_model, dur_model


def apply_preset_to_state(preset_key, road_options):
    p = PRESETS[preset_key]
    st.session_state["sim_road"] = p["segment_id"] if p["segment_id"] in road_options else road_options[0]
    st.session_state["sim_speed_ratio"] = float(p["speed_ratio"])
    st.session_state["sim_elapsed"] = int(p["elapsed_minutes"])
    st.session_state["sim_date"] = p["sim_date"]
    st.session_state["sim_hour"] = int(p["sim_hour"])
    st.session_state["sim_minute"] = int(p["sim_minute"])
    st.session_state["sim_precip"] = float(p["precipitation"])
    st.session_state["sim_temp"] = float(p["temperature"])
    st.session_state["sim_event_scale"] = int(p["event_scale"])
    st.session_state["sim_event_dist"] = float(p["event_distance_km"])


def classify_ratio(ratio):
    if ratio >= 0.85:
        return "Lancar", [24, 155, 95, 225]
    if ratio >= 0.65:
        return "Padat", [235, 165, 20, 225]
    return "Macet", [220, 53, 69, 235]


def build_synthetic_episode_history(
    segment_id,
    segment_name,
    free_flow_speed,
    current_ratio,
    elapsed_minutes,
    sim_ts,
    temperature,
    humidity,
    precipitation,
    wind_speed,
):
    """Construct a clean 15-minute backward snapshot history for duration inference."""
    steps = max(2, int(elapsed_minutes // 15) + 2)
    rows = []
    for idx in range(steps):
        mins_ago = (steps - 1 - idx) * 15
        ts = sim_ts - pd.Timedelta(minutes=mins_ago)
        if mins_ago > elapsed_minutes:
            ratio = 0.91
        elif mins_ago == 0:
            ratio = current_ratio
        else:
            progress = 1.0 - (mins_ago / max(elapsed_minutes, 15))
            ratio = round(0.78 - (0.78 - current_ratio) * progress, 4)
        speed = round(ratio * free_flow_speed, 2)
        rows.append({
            "collected_at": ts.isoformat(),
            "segment_id": segment_id,
            "segment_name": segment_name,
            "traffic_status": "success",
            "weather_status": "success",
            "current_speed": speed,
            "free_flow_speed": free_flow_speed,
            "speed_ratio": ratio,
            "temperature": temperature,
            "humidity": humidity,
            "precipitation": precipitation,
            "wind_speed": wind_speed,
        })
    return pd.DataFrame(rows)


def run_simulated_date_prediction(
    dt_model,
    segment_id,
    profile,
    sim_ts,
    temperature,
    humidity,
    precipitation,
    wind_speed,
    event_scale,
    event_distance_km,
):
    holidays, _, _ = load_reference_data()
    cal = create_calendar_features(sim_ts.date(), holidays)
    hour = sim_ts.hour
    day = sim_ts.dayofweek
    month = sim_ts.month

    nearby = 1 if event_scale > 0 and event_distance_km <= 10.0 else 0
    impact = float(event_scale * np.exp(-event_distance_km / 4.0)) if nearby else 0.0
    rain_prob = float(np.clip(precipitation * 12.0 if precipitation > 0 else 15.0, 0.0, 100.0))

    row = {
        "segment_id": segment_id,
        "free_flow_speed": profile["free_flow_speed"],
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "day_of_week_sin": np.sin(2 * np.pi * day / 7),
        "day_of_week_cos": np.cos(2 * np.pi * day / 7),
        "month_sin": np.sin(2 * np.pi * month / 12),
        "month_cos": np.cos(2 * np.pi * month / 12),
        **cal,
        "temperature": temperature,
        "humidity": humidity,
        "precipitation": precipitation,
        "rain_probability": rain_prob,
        "wind_speed": wind_speed,
        "event_nearby": nearby,
        "event_scale": float(event_scale if nearby else 0.0),
        "event_distance_km": float(event_distance_km if nearby else 15.0),
        "event_impact": impact,
    }
    frame = pd.DataFrame([row])[DATE_FEATURES]
    pred_ratio = float(np.clip(dt_model.predict(frame)[0], 0.20, 1.05))
    return pred_ratio, pred_ratio * profile["free_flow_speed"], cal, nearby, impact


st.set_page_config(
    page_title="Simulasi Skenario | Bandung Traffic",
    page_icon="??",
    layout="wide",
)

st.title("Simulasi Skenario Lalu Lintas (Mode Presentasi)")
st.caption(
    "Uji respons ketiga model prediksi terhadap skenario kemacetan, cuaca ekstrem, dan event lokal "
    "secara interaktif tanpa mengubah data aktual."
)

st.info(
    "**Catatan Demonstrasi:** Halaman ini menggunakan parameter input simulasi yang dapat diatur "
    "secara langsung untuk memperlihatkan perilaku model saat terjadi gangguan lalu lintas, "
    "meskipun kondisi aktual di lapangan sedang lancar."
)

profiles = build_16_road_profiles()
road_options = list(profiles.keys())
st_model, dt_model, dur_model = load_models()

preset_keys = list(PRESETS.keys())
if "sim_preset" not in st.session_state:
    st.session_state["sim_preset"] = preset_keys[0]
if "sim_road" not in st.session_state:
    apply_preset_to_state(st.session_state["sim_preset"], road_options)


def _on_preset_change():
    apply_preset_to_state(st.session_state["sim_preset"], road_options)


preset_name = st.selectbox(
    "Pilih preset skenario presentasi",
    preset_keys,
    key="sim_preset",
    on_change=_on_preset_change,
)
preset = PRESETS[preset_name]
st.caption(preset["description"])

ctrl_col1, ctrl_col2, ctrl_col3 = st.columns(3)
with ctrl_col1:
    selected_id = st.selectbox(
        "Koridor jalan (16 ruas)",
        road_options,
        key="sim_road",
        format_func=lambda sid: f"{profiles[sid]['name']} ({sid})",
    )
    speed_ratio = st.slider(
        "Speed ratio saat ini (0,20 = macet total, 1,00 = lancar)",
        min_value=0.20,
        max_value=1.00,
        step=0.02,
        key="sim_speed_ratio",
    )
    elapsed_minutes = st.slider(
        "Durasi kemacetan yang sudah berlangsung (menit)",
        min_value=0,
        max_value=120,
        step=15,
        key="sim_elapsed",
    )

with ctrl_col2:
    sim_date = st.date_input("Tanggal simulasi", key="sim_date")
    sim_hour = st.slider("Jam simulasi (WIB)", min_value=0, max_value=23, key="sim_hour")
    sim_minute = st.selectbox("Menit", [0, 15, 30, 45], key="sim_minute")

with ctrl_col3:
    precipitation = st.slider(
        "Curah hujan (mm/jam)",
        min_value=0.0,
        max_value=25.0,
        step=0.5,
        key="sim_precip",
    )
    temperature = st.slider(
        "Suhu udara (?C)",
        min_value=18.0,
        max_value=33.0,
        step=0.5,
        key="sim_temp",
    )
    event_scale = st.selectbox(
        "Skala event lokal sekitar koridor",
        [0, 1, 2, 3],
        key="sim_event_scale",
        format_func=lambda s: {
            0: "0 ? Tidak ada event",
            1: "1 ? Event kecil / lokal",
            2: "2 ? Event menengah",
            3: "3 ? Event besar / festival",
        }[s],
    )
    event_distance_km = st.slider(
        "Jarak ke lokasi event (km)",
        min_value=0.2,
        max_value=15.0,
        step=0.2,
        key="sim_event_dist",
    )

profile = profiles[selected_id]
free_flow = float(profile["free_flow_speed"])
current_speed = round(speed_ratio * free_flow, 1)
sim_ts = pd.Timestamp(datetime.combine(sim_date, time(sim_hour, sim_minute)), tz=TIMEZONE)
status_label, status_color = classify_ratio(speed_ratio)

st.divider()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Status simulasi", status_label, f"Ratio {speed_ratio:.2f}")
k2.metric("Kecepatan simulasi", f"{current_speed:.1f} km/jam", f"Arus bebas {free_flow:.1f} km/jam")
k3.metric("Cuaca simulasi", f"{precipitation:.1f} mm/jam", f"{temperature:.1f} ?C")
k4.metric(
    "Dukungan model durasi",
    "Aktif (5 Perintis)" if selected_id in PILOT_DURATION_IDS else "Terbatas (11 Ekspansi)",
    "Short-term & Date-based aktif untuk semua 16 ruas",
)

map_col, st_col = st.columns([1.05, 1.25])

with map_col:
    st.subheader("Peta Koridor & Fokus Simulasi")
    geom_map = {}
    if GEOMETRY_FILE.exists():
        raw_geo = json.loads(GEOMETRY_FILE.read_text(encoding="utf-8"))
        for feat in raw_geo.get("features", []):
            props = feat.get("properties") or {}
            geom = feat.get("geometry") or {}
            sid = props.get("segment_id")
            if sid and geom.get("type") == "LineString" and geom.get("coordinates"):
                geom_map[sid] = {"coordinates": geom["coordinates"]}

    path_rows = []
    point_rows = []
    for sid, p in profiles.items():
        is_selected = sid == selected_id
        r_ratio = speed_ratio if is_selected else 0.88
        r_label, r_rgba = classify_ratio(r_ratio)
        if not is_selected:
            r_rgba = [120, 135, 155, 130]
        feat = geom_map.get(sid)
        if feat and feat.get("coordinates"):
            path_rows.append({
                "name": p["name"],
                "status": r_label if is_selected else "Koridor lain (latar)",
                "speed_text": f"{current_speed:.1f} km/jam (ratio {speed_ratio:.2f})" if is_selected else "Tidak disimulasikan",
                "path": feat["coordinates"],
                "color": r_rgba,
                "width": 11 if is_selected else 5,
            })
        point_rows.append({
            "name": p["name"],
            "status": r_label if is_selected else "Koridor lain",
            "speed_text": f"{current_speed:.1f} km/jam" if is_selected else "-",
            "lon": p["longitude"],
            "lat": p["latitude"],
            "color": r_rgba,
            "radius": 260 if is_selected else 110,
        })

    layers = []
    if path_rows:
        layers.append(
            pdk.Layer(
                "PathLayer",
                data=path_rows,
                get_path="path",
                get_color="color",
                get_width="width",
                width_min_pixels=4,
                pickable=True,
            )
        )
    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            data=point_rows,
            get_position=["lon", "lat"],
            get_fill_color="color",
            get_radius="radius",
            radius_min_pixels=5,
            pickable=True,
        )
    )

    view_state = pdk.ViewState(
        latitude=profile["latitude"],
        longitude=profile["longitude"],
        zoom=12.4,
        pitch=0,
    )
    st.pydeck_chart(
        pdk.Deck(
            layers=layers,
            initial_view_state=view_state,
            tooltip={"text": "{name}\nStatus: {status}\nKecepatan: {speed_text}"},
        ),
        width="stretch",
    )

with st_col:
    st.subheader("1. Prediksi Jangka Pendek (15?180 Menit)")
    if st_model is None:
        st.error("Model jangka pendek belum tersedia. Jalankan python bootstrap_models.py.")
    else:
        obs = {
            "id": selected_id,
            "name": profile["name"],
            "collected_at": sim_ts.isoformat(),
            "traffic_ok": True,
            "weather_ok": True,
            "speed": current_speed,
            "free_flow": free_flow,
            "temperature": temperature,
            "humidity": float(preset["humidity"]),
            "precipitation": precipitation,
            "wind": float(preset["wind_speed"]),
        }
        st_res = predict_multi_horizon(st_model, obs)
        rows = []
        for h, item in sorted(st_res["forecasts"].items()):
            lbl, _ = classify_ratio(item["ratio"])
            rows.append({
                "Horizon (menit)": h,
                "Waktu (WIB)": item["time"].strftime("%H:%M"),
                "Prediksi Speed Ratio": round(item["ratio"], 4),
                "Prediksi Kecepatan (km/jam)": round(item["speed"], 1),
                "Kondisi": lbl,
            })
        st_df = pd.DataFrame(rows)
        st.line_chart(
            st_df.set_index("Horizon (menit)")[["Prediksi Speed Ratio"]],
            height=220,
        )
        st.dataframe(st_df, hide_index=True, width="stretch")

st.divider()

bot_col1, bot_col2 = st.columns(2)

with bot_col1:
    st.subheader("2. Prediksi Berdasarkan Tanggal & Event")
    if dt_model is None:
        st.error("Model date-based belum tersedia. Jalankan python bootstrap_models.py.")
    else:
        dt_ratio, dt_speed, cal_flags, nearby, impact = run_simulated_date_prediction(
            dt_model,
            selected_id,
            profile,
            sim_ts,
            temperature,
            float(preset["humidity"]),
            precipitation,
            float(preset["wind_speed"]),
            event_scale,
            event_distance_km,
        )
        dt_label, _ = classify_ratio(dt_ratio)
        d1, d2 = st.columns(2)
        d1.metric("Speed ratio tipikal skenario", f"{dt_ratio:.3f}", dt_label)
        d2.metric("Estimasi kecepatan", f"{dt_speed:.1f} km/jam", f"Event impact: {impact:.2f}")
        st.caption(
            f"Konteks kalender: weekend={cal_flags['is_weekend']}, "
            f"libur_nasional={cal_flags['is_national_holiday']}, "
            f"event_terdekat={nearby}."
        )

with bot_col2:
    st.subheader("3. Estimasi Sisa Durasi Kemacetan (EKSPERIMENTAL)")
    if selected_id not in PILOT_DURATION_IDS:
        st.warning(
            f"**{profile['name']}** termasuk 11 ruas ekspansi pemantauan. Model sisa durasi "
            "kemacetan hanya dikalibrasi untuk 5 ruas perintis (Dr. Djunjunan, Buah Batu, "
            "Dr. Setiabudi, Amir Machmud, dan Jalan Cibiru)."
        )
    elif dur_model is None:
        st.error("Model durasi kemacetan belum tersedia.")
    elif speed_ratio > 0.80:
        st.info(
            f"Speed ratio simulasi ({speed_ratio:.2f}) berada di atas ambang mulai kemacetan (0,80). "
            "Turunkan slider speed ratio menjadi ? 0,80 untuk mensimulasikan episode kemacetan."
        )
    else:
        hist_df = build_synthetic_episode_history(
            selected_id,
            profile["name"],
            free_flow,
            speed_ratio,
            elapsed_minutes,
            sim_ts,
            temperature,
            float(preset["humidity"]),
            precipitation,
            float(preset["wind_speed"]),
        )
        dur_res = predict_remaining_duration(
            hist_df,
            selected_id,
            dur_model,
            now=sim_ts,
        )
        if dur_res.get("status") == "prediction":
            rem_min = float(dur_res["remaining_duration_minutes"])
            elapsed_obs = float(dur_res.get("elapsed_congestion_minutes", elapsed_minutes))
            rec_time = dur_res.get("estimated_recovery_time")
            c1, c2 = st.columns(2)
            c1.metric(
                "Estimasi sisa durasi",
                f"{rem_min:.0f} menit",
                f"Sudah berlangsung {elapsed_obs:.0f} mnt",
            )
            c2.metric(
                "Perkiraan waktu pulih",
                pd.Timestamp(rec_time).strftime("%H:%M WIB") if rec_time is not None else "-",
                "Ambang pulih >= 0,85",
            )
        elif dur_res.get("status") == "no_congestion":
            st.info("Lalu lintas berada di atas ambang kemacetan; tidak ada sisa durasi macet.")
        else:
            st.warning(dur_res.get("message", "Episode simulasi belum memenuhi syarat inferensi."))
