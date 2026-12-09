"""
Historical Traffic Explorer - Bandung Raya Traffic Forecasting

Visualizes recorded 15-minute telemetry from data/traffic_snapshots.csv
(synced from Supabase) without making external API calls.
"""

import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pydeck as pdk
import streamlit as st

from scripts.road_profiles_16 import build_16_road_profiles

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SNAPSHOT_FILE = DATA_DIR / "traffic_snapshots.csv"
GEOMETRY_FILE = DATA_DIR / "monitoring_road_geometry.geojson"
TIMEZONE = ZoneInfo("Asia/Jakarta")


def classify_ratio(ratio):
    if pd.isna(ratio):
        return "Tidak tersedia", [140, 150, 165, 160]
    if ratio >= 0.85:
        return "Lancar", [24, 155, 95, 225]
    if ratio >= 0.65:
        return "Padat", [235, 165, 20, 225]
    return "Macet", [220, 53, 69, 235]


@st.cache_data(ttl=60, show_spinner="Memuat riwayat observasi...")
def load_history_df():
    if not SNAPSHOT_FILE.exists():
        return pd.DataFrame()
    df = pd.read_csv(SNAPSHOT_FILE)
    if df.empty or "collected_at" not in df.columns:
        return pd.DataFrame()

    ts = pd.to_datetime(df["collected_at"], utc=True, errors="coerce")
    df = df.loc[ts.notna()].copy()
    df["ts_wib"] = ts.loc[ts.notna()].dt.tz_convert(TIMEZONE)
    df["date_wib"] = df["ts_wib"].dt.date
    # Round to nearest 15-minute slot so all 16 roads in one batch align cleanly
    df["slot_wib"] = df["ts_wib"].dt.floor("15min")

    for col in ("current_speed", "free_flow_speed", "speed_ratio", "precipitation", "temperature"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "traffic_status" in df.columns:
        df = df[df["traffic_status"].fillna("success") == "success"].copy()

    return df.sort_values("ts_wib").reset_index(drop=True)


st.set_page_config(
    page_title="Riwayat Lalu Lintas | Bandung Traffic",
    page_icon="???",
    layout="wide",
)

top_l, top_r = st.columns([5, 1])
with top_l:
    st.title("Riwayat Lalu Lintas (Data Aktual 15 Menit)")
    st.caption(
        "Telusuri kondisi lalu lintas dan cuaca yang telah direkam setiap 15 menit pada 16 koridor Bandung Raya."
    )
with top_r:
    st.write("")
    if st.button("? Segarkan Cache", width="stretch"):
        st.cache_data.clear()
        st.rerun()

df = load_history_df()
profiles = build_16_road_profiles()

if df.empty:
    st.warning(
        "Belum ada data riwayat lokal di `data/traffic_snapshots.csv`. "
        "Buka halaman utama (`app_forecast.py`) dan klik **?? Sync Cloud** terlebih dahulu."
    )
    st.stop()

min_date = df["date_wib"].min()
max_date = df["date_wib"].max()

f1, f2, f3 = st.columns([1.2, 1.2, 1.6])
with f1:
    date_range = st.date_input(
        "Rentang tanggal observasi",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key="hist_date_range",
    )
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_d, end_d = date_range
elif isinstance(date_range, tuple) and len(date_range) == 1:
    start_d = end_d = date_range[0]
else:
    start_d = end_d = date_range

filtered = df[(df["date_wib"] >= start_d) & (df["date_wib"] <= end_d)].copy()
if filtered.empty:
    st.info("Tidak ada observasi pada rentang tanggal tersebut.")
    st.stop()

road_ids = [sid for sid in profiles.keys() if sid in set(filtered["segment_id"].dropna())]
if not road_ids:
    road_ids = sorted(filtered["segment_id"].dropna().unique().tolist())

with f2:
    selected_road = st.selectbox(
        "Fokus koridor (grafik & peta)",
        road_ids,
        key="hist_road",
        format_func=lambda sid: f"{profiles[sid]['name']} ({sid})" if sid in profiles else sid,
    )

slots = sorted(filtered["slot_wib"].unique())
# Identify the batch with lowest mean speed_ratio for a one-click rush-hour jump
batch_means = filtered.groupby("slot_wib")["speed_ratio"].mean().dropna()
peak_slot = batch_means.idxmin() if not batch_means.empty else slots[-1]

with f3:
    jump_mode = st.radio(
        "Titik waktu peta historis",
        ["Pilih waktu manual", "Batch terpadat (jam sibuk)", "Batch terbaru"],
        horizontal=True,
        key="hist_jump_mode",
    )

if jump_mode == "Batch terpadat (jam sibuk)":
    selected_slot = peak_slot
elif jump_mode == "Batch terbaru":
    selected_slot = slots[-1]
else:
    selected_slot = st.select_slider(
        "Geser waktu rekaman (WIB)",
        options=slots,
        value=slots[-1],
        format_func=lambda t: pd.Timestamp(t).strftime("%d %b %Y ? %H:%M WIB"),
        key="hist_slot_slider",
    )

slot_df = filtered[filtered["slot_wib"] == selected_slot].copy()
road_hist = filtered[filtered["segment_id"] == selected_road].copy()

# Summary metrics for selected corridor in date range
k1, k2, k3, k4 = st.columns(4)
avg_ratio = road_hist["speed_ratio"].mean()
min_ratio = road_hist["speed_ratio"].min()
min_speed = road_hist["current_speed"].min()
congested_pct = (road_hist["speed_ratio"] < 0.85).mean() * 100.0 if len(road_hist) else 0.0

k1.metric("Total batch terekam", f"{len(slots)} batch", f"{len(filtered):,} baris total")
k2.metric("Rata-rata speed ratio", f"{avg_ratio:.3f}" if pd.notna(avg_ratio) else "-", profiles.get(selected_road, {}).get("name", selected_road))
k3.metric("Kecepatan terendah", f"{min_speed:.1f} km/jam" if pd.notna(min_speed) else "-", f"Min ratio: {min_ratio:.2f}" if pd.notna(min_ratio) else "-")
k4.metric("Proporsi Padat/Macet", f"{congested_pct:.1f}%", "Observasi dengan ratio < 0,85")

st.divider()

map_col, chart_col = st.columns([1.05, 1.25])

with map_col:
    st.subheader(f"Peta Rekaman ? {pd.Timestamp(selected_slot).strftime('%d %b %Y %H:%M WIB')}")
    geom_map = {}
    if GEOMETRY_FILE.exists():
        raw_geo = json.loads(GEOMETRY_FILE.read_text(encoding="utf-8"))
        for feat in raw_geo.get("features", []):
            props = feat.get("properties") or {}
            geom = feat.get("geometry") or {}
            sid = props.get("segment_id")
            if sid and geom.get("type") == "LineString" and geom.get("coordinates"):
                geom_map[sid] = geom["coordinates"]

    latest_by_road = slot_df.sort_values("ts_wib").groupby("segment_id").last().to_dict("index")
    path_rows = []
    point_rows = []
    for sid, p in profiles.items():
        obs = latest_by_road.get(sid)
        ratio = obs.get("speed_ratio") if obs else None
        spd = obs.get("current_speed") if obs else None
        lbl, rgba = classify_ratio(ratio)
        is_focus = sid == selected_road
        spd_txt = f"{spd:.1f} km/jam (ratio {ratio:.2f})" if pd.notna(spd) and pd.notna(ratio) else "Tidak ada data pada slot ini"

        if sid in geom_map:
            path_rows.append({
                "name": p["name"],
                "status": lbl,
                "speed_text": spd_txt,
                "path": geom_map[sid],
                "color": rgba,
                "width": 11 if is_focus else 6,
            })
        point_rows.append({
            "name": p["name"],
            "status": lbl,
            "speed_text": spd_txt,
            "lon": p["longitude"],
            "lat": p["latitude"],
            "color": rgba,
            "radius": 240 if is_focus else 120,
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

    center = profiles.get(selected_road, {"latitude": -6.9175, "longitude": 107.6191})
    st.pydeck_chart(
        pdk.Deck(
            layers=layers,
            initial_view_state=pdk.ViewState(
                latitude=center["latitude"],
                longitude=center["longitude"],
                zoom=11.8,
                pitch=0,
            ),
            tooltip={"text": "{name}\nStatus: {status}\nRekaman: {speed_text}"},
        ),
        width="stretch",
    )

with chart_col:
    st.subheader(f"Tren Historis ? {profiles.get(selected_road, {}).get('name', selected_road)}")
    if road_hist.empty:
        st.info("Tidak ada data untuk koridor ini pada rentang tanggal terpilih.")
    else:
        chart_df = road_hist.set_index("ts_wib")[["speed_ratio"]].rename(
            columns={"speed_ratio": "Speed Ratio Aktual"}
        )
        st.line_chart(chart_df, height=230)

        if "precipitation" in road_hist.columns and road_hist["precipitation"].notna().any():
            rain_df = road_hist.set_index("ts_wib")[["precipitation"]].rename(
                columns={"precipitation": "Curah Hujan (mm/jam)"}
            )
            st.caption("Curah hujan terekam pada periode yang sama:")
            st.bar_chart(rain_df, height=130)

st.divider()
st.subheader("Perbandingan 16 Koridor pada Rentang Tanggal Terpilih")

summary_rows = []
for sid, p in profiles.items():
    sub = filtered[filtered["segment_id"] == sid]
    if sub.empty:
        continue
    summary_rows.append({
        "Koridor": p["name"],
        "Wilayah": p.get("municipality", "-"),
        "Jumlah Sampel": int(len(sub)),
        "Rata-rata Speed Ratio": round(float(sub["speed_ratio"].mean()), 3),
        "Min Speed Ratio": round(float(sub["speed_ratio"].min()), 3),
        "Rata-rata Kecepatan (km/jam)": round(float(sub["current_speed"].mean()), 1),
        "Min Kecepatan (km/jam)": round(float(sub["current_speed"].min()), 1),
        "% Padat/Macet (<0,85)": round(float((sub["speed_ratio"] < 0.85).mean() * 100.0), 1),
    })

if summary_rows:
    sum_df = pd.DataFrame(summary_rows).sort_values("Rata-rata Speed Ratio", ascending=True)
    st.dataframe(sum_df, hide_index=True, width="stretch")
