"""Bandung Raya public traffic monitoring and forecasting dashboard."""

import html
import json
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from congestion_duration_predictor import predict_remaining_duration
from date_forecaster import (
    MODEL_END,
    MODEL_START,
    MODEL_FILE as DATE_MODEL_FILE,
    SEGMENTS as DATE_SEGMENTS,
    predict_date_based,
)
from multi_horizon_predictor import HORIZONS, predict_multi_horizon
from supabase_sync import (
    backfill_local_csv_to_supabase,
    is_supabase_configured,
    load_snapshots_with_cloud_sync,
)
from traffic_dashboard_data import (
    FRESHNESS_LIMIT_MINUTES,
    MODEL_SUPPORTED_ROAD_IDS,
    build_current_observations,
    classify_traffic,
    get_duration_history,
    is_model_supported,
    load_road_catalog,
    observation_timeline,
    selectable_road_ids,
    summarize_observed_congestion,
)
from scripts.traffic_geometry import (
    build_traffic_map_records,
    load_road_geometries,
)


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

ROADS_FILE = DATA_DIR / "duration_monitoring_roads.csv"
SNAPSHOT_FILE = DATA_DIR / "traffic_snapshots.csv"
SHORT_TERM_MODEL_FILE = (
    MODEL_DIR / "traffic_multi_horizon_forecaster_16roads.joblib"
    if (MODEL_DIR / "traffic_multi_horizon_forecaster_16roads.joblib").exists()
    else MODEL_DIR / "traffic_multi_horizon_forecaster.joblib"
)
DURATION_MODEL_FILE = MODEL_DIR / "congestion_duration_forecaster.joblib"
DURATION_REPLAY_SUMMARY_FILE = DATA_DIR / "real_congestion_duration_replay_summary.json"

TIMEZONE = ZoneInfo("Asia/Jakarta")
DISPLAY_HORIZONS = [15, 30, 60, 120, 180]
SNAPSHOT_REQUIRED_COLUMNS = [
    "segment_id",
    "collected_at",
    "traffic_status",
    "weather_status",
    "current_speed",
    "free_flow_speed",
]


st.set_page_config(
    page_title="Lalu Lintas Bandung Raya",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root {
        --accent: #1769aa;
        --accent-hover: #12568c;
        --accent-soft: rgba(23, 105, 170, 0.12);
        --line: rgba(128, 144, 168, 0.24);
        --card-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
        --green-fg: #136c43;
        --green-bg: rgba(24, 121, 78, 0.13);
        --amber-fg: #8c5200;
        --amber-bg: rgba(217, 119, 6, 0.15);
        --red-fg: #a61d14;
        --red-bg: rgba(180, 35, 24, 0.13);
        --neutral-fg: #475569;
        --neutral-bg: rgba(100, 116, 139, 0.14);
        --exp-fg: #704600;
        --exp-bg: #fff0c2;
        --exp-border: #e6c665;
    }

    @media (prefers-color-scheme: dark) {
        :root {
            --accent: #58a6ff;
            --accent-hover: #79b8ff;
            --accent-soft: rgba(88, 166, 255, 0.16);
            --line: rgba(148, 163, 184, 0.24);
            --card-shadow: 0 4px 16px rgba(0, 0, 0, 0.28);
            --green-fg: #56d39b;
            --green-bg: rgba(46, 160, 107, 0.20);
            --amber-fg: #f6b94e;
            --amber-bg: rgba(217, 119, 6, 0.22);
            --red-fg: #ff7b72;
            --red-bg: rgba(248, 81, 73, 0.20);
            --neutral-fg: #cbd5e1;
            --neutral-bg: rgba(148, 163, 184, 0.18);
            --exp-fg: #ffd772;
            --exp-bg: rgba(217, 119, 6, 0.24);
            --exp-border: rgba(246, 185, 78, 0.45);
        }
    }

    [data-theme="dark"] {
        --accent: #58a6ff;
        --accent-hover: #79b8ff;
        --accent-soft: rgba(88, 166, 255, 0.16);
        --line: rgba(148, 163, 184, 0.24);
        --card-shadow: 0 4px 16px rgba(0, 0, 0, 0.28);
        --green-fg: #56d39b;
        --green-bg: rgba(46, 160, 107, 0.20);
        --amber-fg: #f6b94e;
        --amber-bg: rgba(217, 119, 6, 0.22);
        --red-fg: #ff7b72;
        --red-bg: rgba(248, 81, 73, 0.20);
        --neutral-fg: #cbd5e1;
        --neutral-bg: rgba(148, 163, 184, 0.18);
        --exp-fg: #ffd772;
        --exp-bg: rgba(217, 119, 6, 0.24);
        --exp-border: rgba(246, 185, 78, 0.45);
    }

    [data-testid="stHeader"] { background: transparent; }
    .block-container {
        max-width: 1440px;
        padding: 1.6rem 2rem 3rem;
    }
    h1, h2, h3 { letter-spacing: -0.03em; }
    h1 { font-size: clamp(2rem, 3.2vw, 2.75rem); }
    h2 { font-size: clamp(1.4rem, 2vw, 1.85rem); }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--secondary-background-color);
        border: 1px solid var(--line) !important;
        border-radius: 16px;
        box-shadow: var(--card-shadow);
    }
    [data-testid="stMetric"] {
        background: var(--secondary-background-color);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 0.75rem 1rem;
    }
    [data-testid="stMetricLabel"] {
        opacity: 0.82;
    }

    .eyebrow {
        color: var(--accent);
        font-size: 0.75rem;
        font-weight: 750;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 0.35rem;
    }
    .subtitle, .muted, .source-note {
        opacity: 0.84;
        line-height: 1.55;
    }
    .subtitle { font-size: 1.03rem; max-width: 780px; }
    .section-note {
        opacity: 0.84;
        margin-top: -0.35rem;
        margin-bottom: 1.1rem;
        line-height: 1.5;
    }
    .road-heading {
        color: var(--text-color);
        font-size: 1.05rem;
        font-weight: 750;
        margin-bottom: 0.15rem;
    }
    .road-region {
        opacity: 0.78;
        font-size: 0.83rem;
    }
    .road-speed {
        color: var(--text-color);
        font-size: 1.8rem;
        font-weight: 760;
        letter-spacing: -0.04em;
        line-height: 1.15;
        margin-top: 0.65rem;
    }
    .road-speed span {
        opacity: 0.75;
        font-size: 0.88rem;
        font-weight: 550;
        letter-spacing: 0;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.38rem;
        margin: 0.5rem 0 0.2rem;
    }
    .badge {
        display: inline-flex;
        align-items: center;
        border-radius: 999px;
        padding: 0.22rem 0.62rem;
        font-size: 0.75rem;
        font-weight: 700;
        line-height: 1.3;
        margin: 0.25rem 0 0.15rem;
    }
    .badge-row .badge {
        margin: 0;
    }
    .status-normal, .freshness-fresh {
        color: var(--green-fg);
        background: var(--green-bg);
    }
    .status-moderate, .freshness-stale {
        color: var(--amber-fg);
        background: var(--amber-bg);
    }
    .status-severe {
        color: var(--red-fg);
        background: var(--red-bg);
    }
    .status-unavailable, .freshness-unavailable {
        color: var(--neutral-fg);
        background: var(--neutral-bg);
    }
    .experimental {
        display: inline-block;
        color: var(--exp-fg);
        background: var(--exp-bg);
        border: 1px solid var(--exp-border);
        border-radius: 7px;
        padding: 0.16rem 0.48rem;
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.07em;
        vertical-align: middle;
        margin-right: 0.35rem;
    }
    .support-callout {
        color: var(--text-color);
        background: var(--accent-soft);
        border-left: 4px solid var(--accent);
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0 1rem;
        line-height: 1.5;
    }

    .stButton > button, .stFormSubmitButton > button {
        border-radius: 10px;
        font-weight: 650;
    }
    input[type="radio"], input[type="range"] {
        accent-color: var(--accent) !important;
    }
    .stButton > button[kind="primary"],
    .stFormSubmitButton > button[kind="primary"],
    [data-testid="stBaseButton-primary"],
    [data-testid="stBaseButton-primaryFormSubmit"] {
        background: #1769aa;
        border-color: #1769aa;
        color: #ffffff !important;
    }
    .stButton > button[kind="primary"]:hover,
    .stFormSubmitButton > button[kind="primary"]:hover,
    [data-testid="stBaseButton-primary"]:hover,
    [data-testid="stBaseButton-primaryFormSubmit"]:hover {
        background: #12568c;
        border-color: #12568c;
        color: #ffffff !important;
    }

    .traffic-map-legend {
        display: flex;
        flex-wrap: wrap;
        gap: 0.6rem 1.1rem;
        margin: 0.25rem 0 0.75rem;
        opacity: 0.88;
        font-size: 0.88rem;
    }
    .traffic-map-legend-item {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
    }
    .traffic-map-swatch {
        width: 0.7rem;
        height: 0.7rem;
        border-radius: 50%;
        display: inline-block;
    }

    [data-testid="stRadio"] > div[role="radiogroup"] {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.45rem;
        border-bottom: 1px solid var(--line);
        padding-bottom: 0.85rem;
        margin-bottom: 0.35rem;
    }
    [data-testid="stRadio"] label {
        background: var(--secondary-background-color);
        border: 1px solid var(--line);
        border-radius: 10px;
        padding: 0.4rem 0.75rem;
        white-space: normal;
        transition: border-color 0.15s ease, background-color 0.15s ease;
    }
    [data-testid="stRadio"] label:hover {
        border-color: var(--accent);
        background: var(--accent-soft);
    }
    [data-testid="stRadio"] label:has(input:checked) {
        border-color: var(--accent);
        background: var(--accent-soft);
    }

    hr { border-color: var(--line); }
    @media (max-width: 760px) {
        .block-container { padding: 1rem 1rem 2rem; }
        .road-speed { font-size: 1.55rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Memuat model prediksi jangka pendek...")
def load_short_term_model():
    if not SHORT_TERM_MODEL_FILE.is_file():
        raise FileNotFoundError(
            f"Model prediksi jangka pendek tidak ditemukan: {SHORT_TERM_MODEL_FILE}"
        )
    return joblib.load(SHORT_TERM_MODEL_FILE)


@st.cache_resource(show_spinner="Memuat model prediksi berdasarkan tanggal...")
def load_date_model():
    if not DATE_MODEL_FILE.is_file():
        raise FileNotFoundError(
            f"Model prediksi berdasarkan tanggal tidak ditemukan: {DATE_MODEL_FILE}"
        )
    return joblib.load(DATE_MODEL_FILE)


@st.cache_resource(show_spinner="Memuat model estimasi durasi kemacetan...")
def load_duration_model():
    if not DURATION_MODEL_FILE.is_file():
        raise FileNotFoundError(
            f"Model durasi kemacetan tidak ditemukan: {DURATION_MODEL_FILE}"
        )
    return joblib.load(DURATION_MODEL_FILE)


@st.cache_data
def load_roads():
    return load_road_catalog(ROADS_FILE)


@st.cache_data(ttl=30)
def load_snapshot_history():
    if not SNAPSHOT_FILE.is_file():
        if is_supabase_configured():
            history, source, status_msg = load_snapshots_with_cloud_sync(SNAPSHOT_FILE)
            st.session_state["snapshot_sync_source"] = source
            st.session_state["snapshot_sync_status"] = status_msg
            if history is not None and not history.empty:
                return history
        raise FileNotFoundError(f"Data lalu lintas tidak ditemukan: {SNAPSHOT_FILE}")
    try:
        history = pd.read_csv(SNAPSHOT_FILE)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=SNAPSHOT_REQUIRED_COLUMNS)
    if history.empty and not set(SNAPSHOT_REQUIRED_COLUMNS).issubset(history.columns):
        return pd.DataFrame(columns=SNAPSHOT_REQUIRED_COLUMNS)
    return history


@st.cache_data
def load_duration_replay_summary():
    if not DURATION_REPLAY_SUMMARY_FILE.is_file():
        return {}
    with DURATION_REPLAY_SUMMARY_FILE.open("r", encoding="utf-8") as file:
        return json.load(file)


def local_time(value):
    if value is None or pd.isna(value):
        return "Belum tersedia"
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(TIMEZONE)
    else:
        timestamp = timestamp.tz_convert(TIMEZONE)
    return timestamp.strftime("%d %b %Y, %H:%M WIB")


def road_label(road, include_region=False):
    name = road.get("segment_name") or road["segment_id"]
    region = road.get("admin_region")
    if include_region and region:
        return f"{name} · {region}"
    return name


def freshness_label(item):
    return {
        "fresh": "Data terbaru",
        "stale": "Data lama",
        "unavailable": "Belum ada data",
    }.get(item["traffic_freshness"], "Belum ada data")


def render_freshness(item):
    state = item["traffic_freshness"]
    st.markdown(
        f'<span class="badge freshness-{state}">{freshness_label(item)}</span>',
        unsafe_allow_html=True,
    )


def render_current_road_card(item):
    name = html.escape(item["segment_name"])
    region = html.escape(item.get("admin_region") or "Wilayah belum tersedia")
    condition_class = item["condition_key"]
    condition = html.escape(item["condition_label"])
    with st.container(border=True):
        st.markdown(
            f'<div class="road-heading">{name}</div>'
            f'<div class="road-region">{region}</div>',
            unsafe_allow_html=True,
        )
        state = item["traffic_freshness"]
        st.markdown(
            f'<div class="badge-row">'
            f'<span class="badge status-{condition_class}">{condition}</span>'
            f'<span class="badge freshness-{state}">{freshness_label(item)}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if item["traffic_ok"]:
            st.markdown(
                f'<div class="road-speed">{item["speed"]:.0f} '
                f'<span>km/jam</span></div>',
                unsafe_allow_html=True,
            )
            st.caption(
                f"Acuan bebas hambatan {item['free_flow']:.0f} km/jam"
                f" · Rasio {item['speed_ratio']:.0%}"
            )
            st.progress(float(np.clip(item["speed_ratio"], 0, 1)))
            st.caption(f"Terakhir berhasil diamati: {local_time(item['last_success_at'])}")
            if item["traffic_freshness"] == "stale":
                st.caption(
                    f"Pengamatan ini berusia lebih dari {FRESHNESS_LIMIT_MINUTES} menit; "
                    "ditampilkan sebagai data lama."
                )
            if item["latest_attempt_failed"]:
                st.caption(
                    "Pengambilan terbaru gagal; data valid sebelumnya tetap ditampilkan."
                )
            elif item["latest_attempt_unusable"]:
                st.caption(
                    "Pengamatan terbaru tidak lengkap; data valid sebelumnya tetap ditampilkan."
                )
            if item["weather_ok"]:
                weather = f"{item['temperature']:.1f}°C"
                if item["rain"] is not None:
                    weather += f" · Hujan {item['rain']:.1f} mm"
                st.caption(f"Cuaca terakhir tersedia: {weather}")
        else:
            st.caption("Belum ada pengamatan lalu lintas yang berhasil untuk titik ini.")
            if item["last_attempt_at"] is not None:
                st.caption(f"Percobaan terakhir: {local_time(item['last_attempt_at'])}")


def render_live_summary(item):
    if item["traffic_ok"]:
        condition = html.escape(item["condition_label"])
        freshness = html.escape(freshness_label(item))
        st.caption(
            f"Kondisi saat ini: {condition} · {freshness} · "
            f"{item['speed']:.0f} km/jam"
        )
    else:
        st.caption("Kondisi lalu lintas saat ini belum tersedia.")


def render_model_unavailable(road, item, model_name):
    st.markdown(
        f'<div class="support-callout"><strong>{html.escape(road_label(road))}</strong>: '
        f'Data jalan tetap dipantau, tetapi dukungan model {html.escape(model_name)} '
        "belum tersedia untuk ruas ini. Tidak ada prediksi yang dibuat.</div>",
        unsafe_allow_html=True,
    )
    render_live_summary(item)


def render_current_section(roads, observations, history):
    st.header("Lalu lintas saat ini")
    st.markdown(
        '<div class="section-note">Kecepatan terbaru yang berhasil diperoleh '
        "dari pemantauan lapangan; kegagalan pengambilan tidak menggantikan "
        "pengamatan valid sebelumnya.</div>",
        unsafe_allow_html=True,
    )

    region_options = sorted({
        road["admin_region"] for road in roads if road.get("admin_region")
    })
    filter_columns = st.columns([1.5, 1, 1])
    with filter_columns[0]:
        search = st.text_input(
            "Cari jalan",
            placeholder="Nama jalan atau ID",
            key="current_road_search",
        ).strip().casefold()
    with filter_columns[1]:
        selected_region = st.selectbox(
            "Wilayah",
            ["Semua wilayah", *region_options],
            key="current_region_filter",
        )
    with filter_columns[2]:
        condition_options = {
            "Semua kondisi": "all",
            "Lancar": "normal",
            "Padat": "moderate",
            "Macet": "severe",
            "Tidak tersedia": "unavailable",
        }
        selected_condition = st.selectbox(
            "Kondisi lalu lintas",
            list(condition_options),
            key="current_condition_filter",
        )

    visible_roads = []
    for road in roads:
        item = observations[road["segment_id"]]
        if search and search not in (
            f"{road['segment_name']} {road['segment_id']}".casefold()
        ):
            continue
        if selected_region != "Semua wilayah" and road.get("admin_region") != selected_region:
            continue
        condition_filter = condition_options[selected_condition]
        if condition_filter != "all" and item["condition_key"] != condition_filter:
            continue
        visible_roads.append(item)

    st.caption(f"Menampilkan {len(visible_roads)} dari {len(roads)} titik pemantauan.")
    if not visible_roads:
        st.info("Tidak ada ruas yang sesuai dengan filter.")
    else:
        for start in range(0, len(visible_roads), 3):
            columns = st.columns(3)
            for column, item in zip(columns, visible_roads[start:start + 3]):
                with column:
                    render_current_road_card(item)

    with st.expander("Peta kondisi jalan dan titik pemantauan"):
        if not visible_roads:
            st.info("Tidak ada lokasi yang sesuai dengan filter peta.")
            return

        try:
            geometries = load_road_geometries()
        except (OSError, ValueError) as error:
            st.error(f"Geometri jalan tidak dapat dibaca: {error}")
            geometries = {}

        map_records = build_traffic_map_records(
            visible_roads,
            observations,
            geometries,
            timestamp_formatter=local_time,
        )
        path_records = [
            {
                **record,
                "segment_name": html.escape(record["segment_name"]),
            }
            for record in map_records
            if record["path"]
        ]
        point_records = [
            {
                **record,
                "segment_name": html.escape(record["segment_name"]),
            }
            for record in map_records
        ]

        st.markdown(
            '<div class="traffic-map-legend">'
            '<span class="traffic-map-legend-item"><i class="traffic-map-swatch" '
            'style="background:#b42318"></i>Macet berat (&lt;60%)</span>'
            '<span class="traffic-map-legend-item"><i class="traffic-map-swatch" '
            'style="background:#d97706"></i>Padat (60–&lt;85%)</span>'
            '<span class="traffic-map-legend-item"><i class="traffic-map-swatch" '
            'style="background:#18794e"></i>Lancar (≥85%)</span>'
            '<span class="traffic-map-legend-item"><i class="traffic-map-swatch" '
            'style="background:#788494"></i>Data lama/tidak tersedia</span>'
            "</div>",
            unsafe_allow_html=True,
        )
        missing_geometry_count = len(map_records) - len(path_records)
        if missing_geometry_count:
            st.info(
                f"{missing_geometry_count} titik belum memiliki geometri TomTom "
                "tersimpan; lokasi ditampilkan sebagai titik tanpa garis ruas."
            )

        tooltip = {
            "html": (
                "<b>{segment_name}</b><br/>"
                "Kecepatan: {current_speed_display}<br/>"
                "Kecepatan bebas hambatan: {free_flow_speed_display}<br/>"
                "Rasio kecepatan: {speed_ratio_display}<br/>"
                "Pengamatan terakhir: {last_observation}<br/>"
                "Status: {traffic_status}"
            ),
            "style": {
                "backgroundColor": "#17243a",
                "color": "#ffffff",
                "fontSize": "12px",
            },
        }
        layers = []
        if path_records:
            layers.append(pdk.Layer(
                "PathLayer",
                data=path_records,
                get_path="path",
                get_color="color",
                get_width=4,
                width_min_pixels=3,
                pickable=True,
                auto_highlight=True,
            ))
        layers.append(pdk.Layer(
            "ScatterplotLayer",
            data=point_records,
            get_position="point",
            get_radius=18,
            radius_units="meters",
            radius_min_pixels=3,
            radius_max_pixels=6,
            get_fill_color=[255, 255, 255, 210],
            get_line_color=[71, 85, 105, 190],
            line_width_min_pixels=1,
            stroked=True,
            filled=True,
            pickable=True,
            auto_highlight=True,
        ))

        points = [record["point"] for record in map_records]
        center_longitude = sum(point[0] for point in points) / len(points)
        center_latitude = sum(point[1] for point in points) / len(points)
        deck = pdk.Deck(
            layers=layers,
            initial_view_state=pdk.ViewState(
                latitude=center_latitude,
                longitude=center_longitude,
                zoom=8.5 if len(points) > 5 else 10,
                pitch=0,
            ),
            map_style=None,
            tooltip=tooltip,
        )
        st.pydeck_chart(deck, width="stretch")


def render_short_term_section(roads, observations):
    st.header("Perkiraan lalu lintas jangka pendek")
    st.markdown(
        '<div class="section-note">Bandingkan kecepatan saat ini dengan '
        "perkiraan 15 menit hingga 3 jam ke depan.</div>",
        unsafe_allow_html=True,
    )
    st.info(
        "Model jangka pendek (v2) bersifat eksperimental dan dilatih menggunakan "
        "data simulasi untuk 16 ruas jalan (5 jalan perintis dan 11 ruas perluasan "
        "yang dikalibrasi dari kecepatan bebas hambatan TomTom)."
    )

    ids = selectable_road_ids(roads)
    road_by_id = {road["segment_id"]: road for road in roads}
    road_id = st.selectbox(
        "Pilih ruas jalan",
        ids,
        format_func=lambda value: road_label(road_by_id[value], include_region=True),
        key="short_term_road",
    )
    item = observations[road_id]
    road = road_by_id[road_id]
    render_live_summary(item)

    if not is_model_supported(road_id, "short_term"):
        render_model_unavailable(road, item, "jangka pendek")
        return
    if item["traffic_freshness"] != "fresh":
        st.warning(
            "Perkiraan memerlukan pengamatan lalu lintas terbaru. "
            "Pilih ruas dengan data segar atau coba lagi setelah data diperbarui."
        )
        return
    if not item["weather_ok"]:
        st.warning("Perkiraan belum tersedia karena data cuaca terbaru belum lengkap.")
        return

    selected_horizon = st.select_slider(
        "Sorot perkiraan",
        options=HORIZONS,
        value=60,
        format_func=lambda minutes: f"{minutes} menit",
        key="short_term_horizon",
    )
    try:
        model = load_short_term_model()
        observation = {
            **item,
            "id": road_id,
            "name": road["segment_name"],
            "collected_at": item["last_success_at"],
        }
        result = predict_multi_horizon(model, observation)
    except (FileNotFoundError, OSError, ValueError, KeyError, TypeError) as error:
        st.error(f"Perkiraan jangka pendek gagal: {error}")
        return

    current_condition_key, current_condition_label = classify_traffic(
        item["speed_ratio"]
    )
    forecast = result["forecasts"][selected_horizon]
    forecast_condition_key, forecast_condition_label = classify_traffic(
        forecast["ratio"]
    )
    current_column, future_column = st.columns(2)
    with current_column:
        with st.container(border=True):
            st.caption("Kondisi sekarang")
            st.markdown(
                f'<span class="badge status-{current_condition_key}">'
                f'{html.escape(current_condition_label)}</span>'
                f'<div class="road-speed">{item["speed"]:.0f} '
                "<span>km/jam</span></div>",
                unsafe_allow_html=True,
            )
            st.caption(f"Rasio kecepatan: {item['speed_ratio']:.0%}")
    with future_column:
        with st.container(border=True):
            st.caption(f"Perkiraan {selected_horizon} menit lagi")
            st.markdown(
                f'<span class="badge status-{forecast_condition_key}">'
                f'{html.escape(forecast_condition_label)}</span>'
                f'<div class="road-speed">{forecast["speed"]:.0f} '
                "<span>km/jam</span></div>",
                unsafe_allow_html=True,
            )
            st.caption(f"Sekitar pukul {forecast['time'].strftime('%H:%M')} WIB")

    chart_points = [{
        "Menit dari sekarang": 0,
        "Kecepatan (km/jam)": item["speed"],
    }]
    chart_points.extend(
        {
            "Menit dari sekarang": horizon,
            "Kecepatan (km/jam)": result["forecasts"][horizon]["speed"],
        }
        for horizon in DISPLAY_HORIZONS
    )
    st.subheader("Perubahan kecepatan yang diperkirakan")
    st.line_chart(
        pd.DataFrame(chart_points).set_index("Menit dari sekarang"),
        y="Kecepatan (km/jam)",
    )
    forecast_columns = st.columns(len(DISPLAY_HORIZONS))
    for column, horizon in zip(forecast_columns, DISPLAY_HORIZONS):
        with column:
            value = result["forecasts"][horizon]
            st.metric(f"{horizon} menit", f"{value['speed']:.0f} km/jam")
    if result["input_was_clipped"]:
        st.warning(
            "Kecepatan aktual berada di luar rentang input simulasi yang "
            "digunakan saat pelatihan."
        )


def render_date_result(result, live_item):
    ratio_key, ratio_label = classify_traffic(result["predicted_speed_ratio"])
    with st.container(border=True):
        st.markdown(
            f'<div class="road-heading">{html.escape(result["segment_name"])}</div>',
            unsafe_allow_html=True,
        )
        render_live_summary(live_item)
        st.markdown(
            f'<span class="badge status-{ratio_key}">'
            f'{html.escape(ratio_label)} pada waktu terpilih</span>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="road-speed">{result["predicted_speed"]:.0f} '
            "<span>km/jam</span></div>",
            unsafe_allow_html=True,
        )
        st.caption(
            f"{result['predicted_speed_ratio']:.0%} dari kecepatan acuan "
            f"{result['free_flow_speed']:.0f} km/jam"
        )
        weather = result["weather"]
        st.caption(
            f"Cuaca: {weather['temperature']:.1f}°C · "
            f"Kelembapan {weather['humidity']:.0f}% · "
            f"Hujan {weather['precipitation']:.1f} mm"
        )
        st.caption(
            f"Peluang hujan {weather['rain_probability']:.0f}% · "
            f"Sumber: {result['weather_source']}"
        )
        if result["weather_error"]:
            st.caption("Prakiraan cuaca langsung tidak tersedia; digunakan klimatologi bulanan.")
        events = result["event"]["active_events"]
        if events:
            event_names = ", ".join(event["name"] for event in events)
            st.caption(f"Event terverifikasi di sekitar ruas: {event_names}")
        else:
            st.caption("Tidak ada event terverifikasi yang terdeteksi.")


def render_date_section(roads, observations):
    st.header("Perkiraan berdasarkan tanggal")
    st.markdown(
        '<div class="section-note">Pilih tanggal dan waktu untuk melihat '
        "estimasi kondisi lalu lintas, kalender, dan cuaca.</div>",
        unsafe_allow_html=True,
    )
    st.info(
        "Model tanggal (v2) menggunakan informasi kalender resmi, cuaca, dan event "
        "pada data simulasi untuk 16 ruas jalan. Hasil prediksi bersifat eksperimental."
    )

    now_local = datetime.now(TIMEZONE)
    minimum_date = max(MODEL_START, now_local.date())
    if minimum_date > MODEL_END:
        st.warning("Rentang tanggal yang didukung oleh model telah berakhir.")
        return
    default_target = now_local.replace(
        minute=0, second=0, microsecond=0
    ) + timedelta(hours=1)
    if default_target.date() < minimum_date:
        default_target = datetime.combine(
            minimum_date, time(9, 0), tzinfo=TIMEZONE
        )
    if default_target.date() > MODEL_END:
        default_target = datetime.combine(
            MODEL_END, time(9, 0), tzinfo=TIMEZONE
        )

    road_by_id = {road["segment_id"]: road for road in roads}
    road_choices = ["all", *selectable_road_ids(roads)]
    with st.form("date_forecast_form"):
        date_column, time_column = st.columns(2)
        with date_column:
            selected_date = st.date_input(
                "Tanggal",
                value=default_target.date(),
                min_value=minimum_date,
                max_value=MODEL_END,
                key="date_forecast_date",
            )
        with time_column:
            selected_time = st.time_input(
                "Waktu",
                value=default_target.time(),
                step=timedelta(hours=1),
                key="date_forecast_time",
            )
        selected_road = st.selectbox(
            "Ruas jalan",
            road_choices,
            format_func=lambda value: (
                "Semua ruas jalan"
                if value == "all"
                else road_label(road_by_id[value], include_region=True)
            ),
            key="date_forecast_road",
        )
        submitted = st.form_submit_button(
            "Buat perkiraan",
            type="primary",
            use_container_width=True,
        )

    if not submitted:
        return

    target_datetime = datetime.combine(
        selected_date, selected_time, tzinfo=TIMEZONE
    )
    if target_datetime < datetime.now(TIMEZONE):
        st.warning("Pilih waktu saat ini atau waktu mendatang.")
        return

    selected_ids = (
        selectable_road_ids(roads)
        if selected_road == "all"
        else [selected_road]
    )
    supported_ids = [
        road_id for road_id in selected_ids
        if is_model_supported(road_id, "date_based")
    ]
    unsupported_ids = [road_id for road_id in selected_ids if road_id not in supported_ids]
    results = []
    if supported_ids:
        try:
            model = load_date_model()
        except (FileNotFoundError, OSError, ValueError) as error:
            st.error(f"Model tanggal tidak dapat dimuat: {error}")
            model = None
        if model is not None:
            with st.spinner("Menghitung perkiraan untuk jalan yang didukung..."):
                for road_id in supported_ids:
                    try:
                        results.append(
                            predict_date_based(
                                road_id,
                                target_datetime,
                                model=model,
                            )
                        )
                    except (ValueError, KeyError, TypeError, OSError) as error:
                        st.error(
                            f"Perkiraan untuk {road_label(road_by_id[road_id])} "
                            f"gagal: {error}"
                        )

    st.subheader(target_datetime.strftime("%A, %d %B %Y · %H:%M WIB"))
    for start in range(0, len(results), 2):
        columns = st.columns(2)
        for column, result in zip(columns, results[start:start + 2]):
            road_id = next(
                key for key in supported_ids
                if road_by_id[key]["segment_name"] == result["segment_name"]
            )
            with column:
                render_date_result(result, observations[road_id])

    for road_id in unsupported_ids:
        render_model_unavailable(
            road_by_id[road_id],
            observations[road_id],
            "berdasarkan tanggal",
        )

    if not results and not unsupported_ids:
        st.warning("Belum ada perkiraan yang berhasil dibuat.")

    if results:
        with st.expander("Informasi kalender yang digunakan"):
            for result in results:
                calendar = result["calendar"]
                st.markdown(f"**{html.escape(result['segment_name'])}**")
                st.caption(
                    f"Akhir pekan: {'Ya' if calendar['is_weekend'] else 'Tidak'} · "
                    f"Libur nasional: {'Ya' if calendar['is_national_holiday'] else 'Tidak'} · "
                    f"Cuti bersama: {'Ya' if calendar['is_joint_leave'] else 'Tidak'}"
                )
                st.caption(
                    f"Pra/pasca libur: {'Ya' if calendar['is_pre_holiday'] or calendar['is_post_holiday'] else 'Tidak'} · "
                    f"Long weekend: {'Ya' if calendar['is_long_weekend'] else 'Tidak'}"
                )


def describe_observed_congestion(summary):
    status = summary["status"]
    if status == "active":
        return (
            f"Kemacetan telah teramati setidaknya "
            f"{summary['elapsed_minutes']:.0f} menit sejak pertama kali terdeteksi."
        )
    if status == "not_congested":
        return "Tidak ada kemacetan aktif pada pengamatan terbaru."
    if status == "unconfirmed":
        return "Kondisi melambat, tetapi awal kemacetan belum teramati."
    if status == "interrupted":
        return "Riwayat terputus; lama kemacetan belum dapat dipastikan."
    if status == "stale":
        return "Pengamatan sudah lama; riwayat aktif saat ini tidak dapat dipastikan."
    return "Belum ada riwayat lalu lintas yang cukup."


def render_duration_section(roads, observations, history):
    st.header("Sisa durasi kemacetan")
    st.markdown(
        '<div class="section-note"><span class="experimental">EKSPERIMENTAL</span> '
        "Estimasi hanya tersedia untuk lima jalan yang didukung model.</div>",
        unsafe_allow_html=True,
    )
    replay_summary = load_duration_replay_summary()
    recovered = replay_summary.get("recovered_episode_count")
    eligible = replay_summary.get("eligible_prediction_count")
    interval_rate = replay_summary.get(
        "percentage_within_observed_remaining_duration_interval"
    )
    if recovered is not None and eligible is not None and interval_rate is not None:
        limitation = (
            f"Riset awal: {recovered} episode pulih, {eligible} prediksi yang dapat "
            f"dinilai, dan {interval_rate:.0f}% prediksi berada dalam rentang waktu "
            "pemulihan yang teramati."
        )
    else:
        limitation = "Model dilatih dengan data sintetis dan belum tervalidasi independen pada lalu lintas nyata."
    st.warning(
        "Eksperimental — model dilatih menggunakan data sintetis. "
        f"{limitation} Hasil ini bukan jaminan waktu pulih."
    )

    road_by_id = {road["segment_id"]: road for road in roads}
    road_id = st.selectbox(
        "Pilih ruas jalan",
        selectable_road_ids(roads),
        format_func=lambda value: road_label(road_by_id[value], include_region=True),
        key="duration_road",
    )
    road = road_by_id[road_id]
    item = observations[road_id]
    summary = summarize_observed_congestion(history, road_id)

    with st.container(border=True):
        st.markdown(f"**{html.escape(road_label(road, include_region=True))}**")
        render_freshness(item)
        if item["traffic_ok"]:
            condition_key, condition_label = classify_traffic(item["speed_ratio"])
            st.markdown(
                f'<span class="badge status-{condition_key}">'
                f'{html.escape(condition_label)}</span>'
                f'<div class="road-speed">{item["speed"]:.0f} '
                "<span>km/jam</span></div>",
                unsafe_allow_html=True,
            )
            st.caption(
                f"Rasio kecepatan {item['speed_ratio']:.0%} · "
                f"Terakhir berhasil diamati: {local_time(item['last_success_at'])}"
            )
        else:
            st.caption("Kecepatan dan kondisi saat ini belum tersedia.")
        st.write(describe_observed_congestion(summary))

    timeline = observation_timeline(history, road_id)
    if not timeline.empty:
        timeline["Ambang awal kemacetan"] = 0.80
        st.caption("Riwayat rasio kecepatan dari pengamatan yang berhasil.")
        st.line_chart(timeline)
    else:
        st.caption("Grafik riwayat belum tersedia karena belum ada pengamatan valid.")

    if not is_model_supported(road_id, "duration"):
        render_model_unavailable(road, item, "durasi kemacetan")
        st.caption(
            "Riwayat pengamatan di atas hanya menunjukkan kondisi yang tercatat; "
            "model durasi tidak digunakan untuk ruas ini."
        )
        return
    if not item["traffic_ok"]:
        st.info("Belum tersedia pengamatan lalu lintas valid untuk menjalankan estimasi.")
        return

    duration_history = get_duration_history(history, road_id, item)
    try:
        model = load_duration_model()
        result = predict_remaining_duration(
            duration_history,
            road_id,
            model,
            now=pd.Timestamp.now(tz=TIMEZONE),
        )
    except (FileNotFoundError, OSError, ValueError, KeyError, TypeError) as error:
        st.error(f"Estimasi durasi tidak dapat dihitung: {error}")
        return

    if result["status"] == "prediction":
        estimate, recovery_column = st.columns(2)
        with estimate:
            st.metric(
                "Perkiraan sisa waktu",
                f"{result['remaining_duration_minutes']:.0f} menit",
            )
            st.caption(
                f"Durasi kemacetan yang telah teramati: "
                f"{result['elapsed_congestion_minutes']:.0f} menit"
            )
        with recovery_column:
            st.metric(
                "Perkiraan waktu pulih",
                pd.Timestamp(result["estimated_recovery_time"]).strftime("%H:%M WIB"),
            )
        st.caption(
            "Estimasi menggunakan riwayat yang tersedia sampai pengamatan terbaru; "
            "waktu pulih sebenarnya dapat berbeda."
        )
    elif result["status"] == "no_congestion":
        st.info(result["message"])
    else:
        st.info(f"Estimasi belum tersedia: {result['message']}")


def main():
    try:
        roads = load_roads()
    except (FileNotFoundError, OSError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Daftar lokasi pemantauan tidak dapat dibaca: {error}")
        st.stop()

    try:
        history = load_snapshot_history()
    except (FileNotFoundError, OSError, ValueError, pd.errors.ParserError) as error:
        st.warning(f"Data pengamatan belum dapat dibuka: {error}")
        history = pd.DataFrame(columns=SNAPSHOT_REQUIRED_COLUMNS)

    try:
        observations = build_current_observations(
            history,
            roads,
            now=pd.Timestamp.now(tz=TIMEZONE),
        )
    except ValueError as error:
        st.error(f"Struktur data pengamatan tidak sesuai: {error}")
        st.stop()

    title_column, refresh_column = st.columns([4, 1])
    with title_column:
        st.markdown('<div class="eyebrow">LAYANAN INFORMASI JALAN</div>', unsafe_allow_html=True)
        st.title("Lalu Lintas Bandung Raya")
        st.markdown(
            '<div class="subtitle">Pantau kondisi jalan saat ini dan lihat '
            "perkiraan lalu lintas untuk membantu merencanakan perjalanan.</div>",
            unsafe_allow_html=True,
        )
    with refresh_column:
        st.write("")
        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            if st.button(
                "↻ Muat ulang",
                type="primary",
                use_container_width=True,
                key="refresh_snapshots",
            ):
                # Refreshes local snapshot cache without making external API calls.
                load_snapshot_history.clear()
                st.rerun()
        with btn_col2:
            if st.button(
                "☁️ Sync Cloud",
                use_container_width=True,
                key="sync_supabase_snapshots",
                disabled=not is_supabase_configured(),
                help="Sinkronkan snapshot lokal <-> Supabase",
            ):
                backfill_local_csv_to_supabase(SNAPSHOT_FILE)
                _, src, msg = load_snapshots_with_cloud_sync(SNAPSHOT_FILE)
                st.session_state["snapshot_sync_source"] = src
                st.session_state["snapshot_sync_status"] = msg
                load_snapshot_history.clear()
                st.rerun()

    st_count = len(MODEL_SUPPORTED_ROAD_IDS["short_term"])
    dur_count = len(MODEL_SUPPORTED_ROAD_IDS["duration"])
    st.caption(
        f"{len(roads)} lokasi dipantau · Prediksi ML (jangka pendek & tanggal): "
        f"{st_count} ruas · Durasi kemacetan: {dur_count} ruas perintis · Waktu lokal WIB"
    )

    sections = [
        "Lalu lintas saat ini",
        "Perkiraan jangka pendek",
        "Perkiraan berdasarkan tanggal",
        "Sisa durasi kemacetan",
    ]
    section = st.radio(
        "Bagian dashboard",
        sections,
        horizontal=True,
        label_visibility="collapsed",
        key="dashboard_section",
    )

    if section == "Lalu lintas saat ini":
        render_current_section(roads, observations, history)
    elif section == "Perkiraan jangka pendek":
        render_short_term_section(roads, observations)
    elif section == "Perkiraan berdasarkan tanggal":
        render_date_section(roads, observations)
    else:
        render_duration_section(roads, observations, history)

    st.divider()
    st.caption(
        "Data kondisi jalan: TomTom · Cuaca: Open-Meteo · "
        "Model prediksi bersifat eksperimental dan belum menjamin kondisi aktual."
    )


if __name__ == "__main__":
    main()
