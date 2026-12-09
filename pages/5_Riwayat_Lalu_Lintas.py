"""
Historical Traffic Explorer - Bandung Raya Traffic Forecasting

User-friendly view of recorded 15-minute traffic speeds and weather
across 16 Bandung Raya corridors.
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
ALL_ROADS_KEY = "__ALL__"


def classify_status(ratio):
    if pd.isna(ratio):
        return "Belum ada data", [140, 150, 165, 160]
    if ratio >= 0.85:
        return "Lancar", [24, 155, 95, 225]
    if ratio >= 0.65:
        return "Padat", [235, 165, 20, 225]
    return "Macet", [220, 53, 69, 235]


def describe_weather(precip):
    if pd.isna(precip):
        return "-"
    if precip >= 2.5:
        return f"Hujan Lebat ({precip:.1f} mm)"
    if precip > 0.1:
        return f"Hujan Ringan ({precip:.1f} mm)"
    return "Cerah / Berawan"


@st.cache_data(ttl=60, show_spinner="Memuat riwayat lalu lintas...")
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
    st.title("Riwayat Kondisi Lalu Lintas")
    st.caption(
        "Lihat kembali kondisi jalan dan cuaca di Bandung Raya berdasarkan rekaman setiap 15 menit."
    )
with top_r:
    st.write("")
    if st.button("? Perbarui", width="stretch"):
        st.cache_data.clear()
        st.rerun()

df = load_history_df()
profiles = build_16_road_profiles()

if df.empty:
    st.warning(
        "Belum ada rekaman riwayat lokal. Buka halaman utama lalu klik **?? Sync Cloud** terlebih dahulu."
    )
    st.stop()

min_date = df["date_wib"].min()
max_date = df["date_wib"].max()
default_start = max(min_date, (pd.Timestamp(max_date) - pd.Timedelta(days=14)).date())

f1, f2, f3 = st.columns([1.15, 1.35, 1.5])
with f1:
    date_range = st.date_input(
        "Tanggal rekaman",
        value=(default_start, max_date),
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
    st.info("Tidak ada rekaman pada tanggal yang dipilih.")
    st.stop()

road_ids = [sid for sid in profiles.keys() if sid in set(filtered["segment_id"].dropna())]
if not road_ids:
    road_ids = sorted(filtered["segment_id"].dropna().unique().tolist())

select_options = [ALL_ROADS_KEY] + road_ids

with f2:
    selected_road = st.selectbox(
        "Lokasi jalan",
        select_options,
        index=0,
        key="hist_road",
        format_func=lambda sid: "Seluruh Lokasi (16 Koridor)" if sid == ALL_ROADS_KEY else profiles.get(sid, {}).get("name", sid),
    )

is_all_mode = selected_road == ALL_ROADS_KEY

if is_all_mode:
    valid_hist = filtered.dropna(subset=["current_speed", "speed_ratio", "slot_wib"]).copy()
    available_slots = sorted(valid_hist["slot_wib"].unique()) if not valid_hist.empty else sorted(filtered["slot_wib"].unique())
    batch_stats = (
        valid_hist.groupby("slot_wib")
        .agg(mean_ratio=("speed_ratio", "mean"), road_count=("segment_id", "nunique"))
    )
    min_cov = max(1, int(batch_stats["road_count"].max() * 0.5)) if not batch_stats.empty else 1
    valid_batches = batch_stats[batch_stats["road_count"] >= min_cov]
    if not valid_batches.empty:
        peak_slot = valid_batches["mean_ratio"].idxmin()
    elif not batch_stats.empty:
        peak_slot = batch_stats["mean_ratio"].idxmin()
    else:
        peak_slot = available_slots[-1]
else:
    valid_hist = filtered[filtered["segment_id"] == selected_road].dropna(subset=["current_speed", "speed_ratio", "slot_wib"]).copy()
    available_slots = sorted(valid_hist["slot_wib"].unique()) if not valid_hist.empty else sorted(filtered["slot_wib"].unique())
    if not valid_hist.empty:
        peak_slot = valid_hist.loc[valid_hist["speed_ratio"].idxmin(), "slot_wib"]
    else:
        peak_slot = available_slots[-1]

with f3:
    jump_mode = st.radio(
        "Waktu tampilan",
        ["Pilih jam manual", "Waktu paling padat", "Rekaman terbaru"],
        horizontal=True,
        key="hist_jump_mode",
    )

if jump_mode == "Waktu paling padat":
    selected_slot = peak_slot
elif jump_mode == "Rekaman terbaru":
    selected_slot = available_slots[-1]
else:
    selected_slot = st.select_slider(
        "Geser waktu rekaman (WIB)",
        options=available_slots,
        value=available_slots[-1],
        format_func=lambda t: pd.Timestamp(t).strftime("%d %b %Y - %H:%M WIB"),
        key="hist_slot_slider",
    )

slot_df = filtered[filtered["slot_wib"] == selected_slot].copy()

# 3 clean, intuitive KPI cards
k1, k2, k3 = st.columns(3)
time_label = pd.Timestamp(selected_slot).strftime("%d %b %Y, %H:%M WIB")

if is_all_mode:
    slot_latest = slot_df.sort_values("ts_wib").groupby("segment_id").last()
    congested_now = int((slot_latest["speed_ratio"] < 0.85).sum()) if not slot_latest.empty else 0
    total_now = int(len(slot_latest))
    avg_spd_now = slot_latest["current_speed"].mean() if not slot_latest.empty else float("nan")
    avg_precip_now = slot_latest["precipitation"].mean() if "precipitation" in slot_latest.columns and not slot_latest.empty else float("nan")

    k1.metric(
        "Kondisi Jaringan",
        f"{congested_now} dari {total_now} ruas padat",
        time_label,
    )
    k2.metric(
        "Rata-rata Kecepatan",
        f"{avg_spd_now:.0f} km/jam" if pd.notna(avg_spd_now) else "-",
        "Seluruh koridor pada jam terpilih",
    )
    k3.metric(
        "Cuaca Saat Itu",
        describe_weather(avg_precip_now),
        f"{len(available_slots)} titik waktu terekam",
    )
else:
    obs_rows = slot_df[slot_df["segment_id"] == selected_road]
    obs = obs_rows.iloc[-1] if not obs_rows.empty else None
    if obs is not None and pd.notna(obs.get("current_speed")):
        status_txt, _ = classify_status(obs.get("speed_ratio"))
        spd_txt = f"{obs['current_speed']:.0f} km/jam"
        ff_val = obs.get("free_flow_speed")
        ff_txt = f"Normal lancar ~{ff_val:.0f} km/jam" if pd.notna(ff_val) else time_label
        weather_txt = describe_weather(obs.get("precipitation"))
    else:
        status_txt = "Belum ada data"
        spd_txt = "-"
        ff_txt = time_label
        weather_txt = "-"

    k1.metric("Status Lalu Lintas", status_txt, time_label)
    k2.metric("Kecepatan Tercatat", spd_txt, ff_txt)
    k3.metric("Cuaca Saat Itu", weather_txt, profiles.get(selected_road, {}).get("municipality", "Bandung Raya"))

st.divider()

map_col, chart_col = st.columns([1.05, 1.2])

with map_col:
    st.subheader(f"Peta Kondisi Jalan ({pd.Timestamp(selected_slot).strftime('%H:%M WIB')})")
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
        lbl, rgba = classify_status(ratio)

        if is_all_mode:
            line_width = 8
            pt_radius = 155
        else:
            is_focus = sid == selected_road
            if not is_focus:
                rgba = [rgba[0], rgba[1], rgba[2], 115]
            line_width = 12 if is_focus else 5
            pt_radius = 260 if is_focus else 105

        spd_txt = f"{spd:.0f} km/jam" if pd.notna(spd) else "Belum ada rekaman"

        if sid in geom_map:
            path_rows.append({
                "name": p["name"],
                "status": lbl,
                "speed_text": spd_txt,
                "path": geom_map[sid],
                "color": rgba,
                "width": line_width,
            })
        point_rows.append({
            "name": p["name"],
            "status": lbl,
            "speed_text": spd_txt,
            "lon": p["longitude"],
            "lat": p["latitude"],
            "color": rgba,
            "radius": pt_radius,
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

    if is_all_mode:
        view_lat, view_lon, view_zoom = -6.95, 107.65, 10.6
    else:
        center = profiles.get(selected_road, {"latitude": -6.9175, "longitude": 107.6191})
        view_lat, view_lon, view_zoom = center["latitude"], center["longitude"], 12.3

    st.pydeck_chart(
        pdk.Deck(
            layers=layers,
            initial_view_state=pdk.ViewState(
                latitude=view_lat,
                longitude=view_lon,
                zoom=view_zoom,
                pitch=0,
            ),
            tooltip={"text": "{name}\nKondisi: {status}\nKecepatan: {speed_text}"},
        ),
        width="stretch",
    )
    st.caption("Keterangan warna: ?? Lancar   ?? Padat   ?? Macet")

with chart_col:
    if is_all_mode:
        st.subheader("Perubahan Kecepatan Rata-rata (km/jam)")
        if valid_hist.empty:
            st.info("Belum ada data grafik untuk tanggal ini.")
        else:
            spd_series = (
                valid_hist.groupby("slot_wib")["current_speed"]
                .mean()
                .rename("Kecepatan Rata-rata (km/jam)")
                .to_frame()
            )
            st.line_chart(spd_series, height=270)
            st.caption("Penurunan garis menunjukkan jam-jam ketika arus kendaraan melambat.")
    else:
        road_title = profiles.get(selected_road, {}).get("name", selected_road)
        st.subheader(f"Perubahan Kecepatan - {road_title}")
        if valid_hist.empty:
            st.info("Belum ada data grafik untuk koridor ini.")
        else:
            chart_cols = {"current_speed": "Kecepatan Aktual (km/jam)"}
            if "free_flow_speed" in valid_hist.columns and valid_hist["free_flow_speed"].notna().any():
                chart_cols["free_flow_speed"] = "Batas Lancar Normal (km/jam)"
            chart_df = valid_hist.set_index("ts_wib")[list(chart_cols.keys())].rename(columns=chart_cols)
            st.line_chart(chart_df, height=270)
            st.caption("Semakin dekat garis biru ke garis batas normal, semakin lancar arus lalu lintas.")

st.divider()
st.subheader(f"Daftar Kondisi 16 Ruas Jalan ({pd.Timestamp(selected_slot).strftime('%d %b %Y, %H:%M WIB')})")

latest_by_road = slot_df.sort_values("ts_wib").groupby("segment_id").last().to_dict("index")
table_rows = []
for sid, p in profiles.items():
    obs = latest_by_road.get(sid)
    ratio = obs.get("speed_ratio") if obs else None
    spd = obs.get("current_speed") if obs else None
    precip = obs.get("precipitation") if obs else None
    lbl, _ = classify_status(ratio)
    badge = {"Lancar": "?? Lancar", "Padat": "?? Padat", "Macet": "?? Macet"}.get(lbl, "? Belum ada data")

    sub = filtered[filtered["segment_id"] == sid]
    avg_spd = sub["current_speed"].mean() if not sub.empty else float("nan")

    table_rows.append({
        "Ruas Jalan": p["name"],
        "Wilayah": p.get("municipality", "-"),
        "Kondisi Saat Itu": badge,
        "Kecepatan": f"{spd:.0f} km/jam" if pd.notna(spd) else "-",
        "Rata-rata Periode Ini": f"{avg_spd:.0f} km/jam" if pd.notna(avg_spd) else "-",
        "Cuaca": describe_weather(precip),
        "_sort": float(ratio) if pd.notna(ratio) else 9.0,
    })

if table_rows:
    out_df = pd.DataFrame(table_rows).sort_values("_sort", ascending=True).drop(columns=["_sort"])
    st.dataframe(out_df, hide_index=True, width="stretch")
