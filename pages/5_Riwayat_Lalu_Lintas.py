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
ALL_ROADS_KEY = "__ALL__"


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
        "Telusuri rekaman kecepatan dan cuaca setiap 15 menit secara menyeluruh maupun per koridor Bandung Raya."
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
default_start = max(min_date, (pd.Timestamp(max_date) - pd.Timedelta(days=14)).date())

f1, f2, f3 = st.columns([1.15, 1.35, 1.5])
with f1:
    date_range = st.date_input(
        "Rentang tanggal observasi",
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
    st.info("Tidak ada observasi pada rentang tanggal tersebut.")
    st.stop()

road_stds = filtered.groupby("segment_id")["speed_ratio"].std().fillna(0.0).to_dict()
road_ids = [sid for sid in profiles.keys() if sid in set(filtered["segment_id"].dropna())]
if not road_ids:
    road_ids = sorted(filtered["segment_id"].dropna().unique().tolist())

select_options = [ALL_ROADS_KEY] + road_ids


def format_road_option(sid):
    if sid == ALL_ROADS_KEY:
        return "Seluruh Lokasi (16 Koridor)"
    base_name = profiles[sid]["name"] if sid in profiles else sid
    if road_stds.get(sid, 0.0) < 1e-6:
        return f"{base_name} [Baseline Statis]"
    return base_name


with f2:
    selected_road = st.selectbox(
        "Cakupan lokasi",
        select_options,
        index=0,
        key="hist_road",
        format_func=format_road_option,
    )

is_all_mode = selected_road == ALL_ROADS_KEY

if is_all_mode:
    valid_hist = filtered.dropna(subset=["speed_ratio", "slot_wib"]).copy()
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
    peak_label = "Batch terpadat (jaringan)"
else:
    valid_hist = filtered[filtered["segment_id"] == selected_road].dropna(subset=["speed_ratio", "slot_wib"]).copy()
    is_static_probe = road_stds.get(selected_road, 0.0) < 1e-6
    if is_static_probe:
        st.info(
            "**Catatan Telemetri (Minim Probe GPS):** Koridor luar kota/pegunungan ini memiliki kepadatan probe GPS "
            "real-time yang rendah pada TomTom, sehingga API mengembalikan kecepatan *free-flow* statis (`ratio = 1,000`). "
            "Pilih **Seluruh Lokasi (16 Koridor)** atau koridor arteri perkotaan (seperti **Cibiru**, **Amir Machmud**, **Buahbatu**, atau **Djunjunan**) untuk melihat fluktuasi kemacetan aktual."
        )
    available_slots = sorted(valid_hist["slot_wib"].unique()) if not valid_hist.empty else sorted(filtered["slot_wib"].unique())
    if not valid_hist.empty:
        peak_slot = valid_hist.loc[valid_hist["speed_ratio"].idxmin(), "slot_wib"]
    else:
        peak_slot = available_slots[-1]
    peak_label = "Batch terpadat (koridor ini)"

with f3:
    jump_mode = st.radio(
        "Titik waktu peta historis",
        ["Pilih waktu manual", "Batch terpadat", "Batch terbaru"],
        horizontal=True,
        key="hist_jump_mode",
    )

if jump_mode == "Batch terpadat":
    selected_slot = peak_slot
elif jump_mode == "Batch terbaru":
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

k1, k2, k3, k4 = st.columns(4)
avg_ratio = valid_hist["speed_ratio"].mean() if not valid_hist.empty else float("nan")
congested_pct = (valid_hist["speed_ratio"] < 0.85).mean() * 100.0 if not valid_hist.empty else 0.0

if is_all_mode:
    slot_active_count = int(slot_df["segment_id"].nunique())
    slot_mean_ratio = slot_df["speed_ratio"].mean()
    k1.metric(
        "Rata-rata jaringan (waktu terpilih)",
        f"{slot_mean_ratio:.3f}" if pd.notna(slot_mean_ratio) else "-",
        f"{slot_active_count}/{len(profiles)} koridor pada {pd.Timestamp(selected_slot).strftime('%H:%M WIB')}",
    )
    k2.metric(
        "Rata-rata keseluruhan",
        f"{avg_ratio:.3f}" if pd.notna(avg_ratio) else "-",
        f"{len(available_slots)} batch ({len(valid_hist):,} observasi)",
    )
    if not valid_hist.empty and valid_hist["current_speed"].notna().any():
        min_row = valid_hist.loc[valid_hist["current_speed"].idxmin()]
        min_road_name = profiles.get(min_row["segment_id"], {}).get("name", min_row["segment_id"])
        k3.metric(
            "Kecepatan terendah terekam",
            f"{min_row['current_speed']:.1f} km/jam",
            f"{min_road_name} (ratio {min_row['speed_ratio']:.2f})",
        )
    else:
        k3.metric("Kecepatan terendah terekam", "-", "-")
    k4.metric("Proporsi Padat/Macet", f"{congested_pct:.1f}%", "Seluruh observasi dengan ratio < 0,85")
else:
    selected_obs_rows = slot_df[slot_df["segment_id"] == selected_road]
    selected_obs = selected_obs_rows.iloc[-1] if not selected_obs_rows.empty else None
    min_ratio = valid_hist["speed_ratio"].min() if not valid_hist.empty else float("nan")
    min_speed = valid_hist["current_speed"].min() if not valid_hist.empty else float("nan")

    if selected_obs is not None and pd.notna(selected_obs.get("current_speed")):
        slot_speed_val = f"{selected_obs['current_speed']:.1f} km/jam"
        slot_ratio_sub = f"Ratio {selected_obs['speed_ratio']:.2f} pada {pd.Timestamp(selected_slot).strftime('%H:%M WIB')}"
    else:
        slot_speed_val = "-"
        slot_ratio_sub = "Tidak ada data pada slot ini"

    k1.metric("Kecepatan pada waktu terpilih", slot_speed_val, slot_ratio_sub)
    k2.metric("Rata-rata speed ratio", f"{avg_ratio:.3f}" if pd.notna(avg_ratio) else "-", f"{len(valid_hist)} sampel terekam")
    k3.metric("Kecepatan terendah", f"{min_speed:.1f} km/jam" if pd.notna(min_speed) else "-", f"Min ratio: {min_ratio:.2f}" if pd.notna(min_ratio) else "-")
    k4.metric("Proporsi Padat/Macet", f"{congested_pct:.1f}%", "Observasi koridor dengan ratio < 0,85")

st.divider()

map_col, chart_col = st.columns([1.05, 1.25])

with map_col:
    st.subheader(f"Peta Rekaman - {pd.Timestamp(selected_slot).strftime('%d %b %Y %H:%M WIB')}")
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

        if is_all_mode:
            line_width = 8
            pt_radius = 155
        else:
            is_focus = sid == selected_road
            if not is_focus:
                rgba = [rgba[0], rgba[1], rgba[2], 125]
            line_width = 12 if is_focus else 5
            pt_radius = 260 if is_focus else 105

        spd_txt = f"{spd:.1f} km/jam (ratio {ratio:.2f})" if pd.notna(spd) and pd.notna(ratio) else "Tidak ada data pada slot ini"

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
            tooltip={"text": "{name}\nStatus: {status}\nRekaman: {speed_text}"},
        ),
        width="stretch",
    )

with chart_col:
    if is_all_mode:
        st.subheader("Tren Historis - Rata-rata Seluruh Koridor")
        if valid_hist.empty:
            st.info("Tidak ada data pada rentang tanggal terpilih.")
        else:
            dynamic_sids = {sid for sid, s in road_stds.items() if s >= 1e-6}
            all_series = valid_hist.groupby("slot_wib")["speed_ratio"].mean().rename("Rata-rata 16 Koridor")
            if dynamic_sids:
                dyn_series = (
                    valid_hist[valid_hist["segment_id"].isin(dynamic_sids)]
                    .groupby("slot_wib")["speed_ratio"]
                    .mean()
                    .rename("Rata-rata 12 Koridor Dinamis")
                )
                chart_df = pd.concat([all_series, dyn_series], axis=1)
            else:
                chart_df = all_series.to_frame()
            st.line_chart(chart_df, height=230)

            if "precipitation" in valid_hist.columns and valid_hist["precipitation"].notna().any():
                rain_df = (
                    valid_hist.groupby("slot_wib")["precipitation"]
                    .mean()
                    .rename("Curah Hujan Rata-rata (mm/jam)")
                    .to_frame()
                )
                st.caption("Curah hujan rata-rata wilayah pada periode yang sama:")
                st.bar_chart(rain_df, height=130)
    else:
        st.subheader(f"Tren Historis - {profiles.get(selected_road, {}).get('name', selected_road)}")
        if valid_hist.empty:
            st.info("Tidak ada data untuk koridor ini pada rentang tanggal terpilih.")
        else:
            chart_df = valid_hist.set_index("ts_wib")[["speed_ratio"]].rename(
                columns={"speed_ratio": "Speed Ratio Aktual"}
            )
            st.line_chart(chart_df, height=230)

            if "precipitation" in valid_hist.columns and valid_hist["precipitation"].notna().any():
                rain_df = valid_hist.set_index("ts_wib")[["precipitation"]].rename(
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
    std_val = float(sub["speed_ratio"].std()) if len(sub) > 1 else 0.0
    probe_status = "Dinamis (Probe Aktif)" if std_val >= 1e-6 else "Baseline Statis (Minim Probe)"
    summary_rows.append({
        "Koridor": p["name"],
        "Wilayah": p.get("municipality", "-"),
        "Cakupan Telemetri": probe_status,
        "Jumlah Sampel": int(len(sub)),
        "Rata-rata Speed Ratio": round(float(sub["speed_ratio"].mean()), 3),
        "Min Speed Ratio": round(float(sub["speed_ratio"].min()), 3),
        "Rata-rata Kecepatan (km/jam)": round(float(sub["current_speed"].mean()), 1),
        "Min Kecepatan (km/jam)": round(float(sub["current_speed"].min()), 1),
        "% Padat/Macet (<0,85)": round(float((sub["speed_ratio"] < 0.85).mean() * 100.0), 1),
    })

if summary_rows:
    sum_df = pd.DataFrame(summary_rows).sort_values(
        ["Rata-rata Speed Ratio", "Min Speed Ratio"], ascending=[True, True]
    )
    st.dataframe(sum_df, hide_index=True, width="stretch")
