# Bandung Raya Traffic Forecasting & Monitoring System

Interactive traffic monitoring, multi-horizon forecasting, and scenario simulation dashboard covering **16 key corridors across Bandung Raya** (Bandung City, Cimahi, Bandung Regency, West Bandung, and Jatinangor?Sumedang).

---

## Two-Device Presentation Architecture

This project splits data collection and live demonstration across two machines:

1. **Device A ? Primary Collector (Home Laptop, Plugged In):** Runs `scripts/collect_traffic_expanded.py` silently every 15 minutes via Windows Task Scheduler (`MSFT_TaskTimeTrigger`), appending observations locally and uploading them to **Supabase**. Keep Windows sleep disabled while plugged in so collection runs uninterrupted.
2. **Device B ? Presentation Laptop (Friend's Laptop, Demo Only):** Clones this repository, rebuilds the deterministic `.joblib` models locally, and pulls live snapshots from **Supabase** without running any background collector or needing a TomTom API key.

---

## System Overview

* **Live Telemetry & Map (`app_forecast.py`)**: Displays real-time traffic speed ratios, Open-Meteo weather context, and road geometries across 16 corridors, backed by local CSV storage and **Supabase** cloud synchronization.
* **Three Forecasting Models**:
  1. **Short-Term Multi-Horizon (`15?180 min`)**: Multi-output Random Forest predicting speed ratios across 12 horizons for all 16 corridors.
  2. **Date-Based Forecasting**: Random Forest predicting corridor speed ratios for any target date/hour using calendar holidays, weather forecasts/climatology, and local events across all 16 corridors.
  3. **Congestion Remaining-Duration *(Experimental)***: Random Forest estimating minutes until recovery (`speed_ratio >= 0.85`) for the 5 pilot corridors (`djunjunan`, `buahbatu`, `setiabudi`, `amir_machmud`, `cibiru`).
* **Model Validation (`pages/2_Validasi_Model.py`)**: Chronological synthetic evaluation benchmarks with a toggle between **v2 (16 Corridors)** and **v1 (5-Corridor Baseline)**.
* **Model Lab (`pages/3_Model_Lab.py`)**: Residual diagnostics, subgroup metrics, and real-data replay inspection.
* **Interactive Presentation Simulator (`pages/4_Simulasi_Demo.py`)**: Offline scenario testing with presets (*Heavy Rain + Rush Hour*, *45-Minute Prolonged Congestion*, *Weekend + Major Local Event*, and *Normal Free-Flow*).

---

## Setup on the Presentation Laptop (Device B)

Trained Random Forest binaries (`models/*.joblib`, ~2 GB) and regenerable synthetic training datasets (`data/synthetic_*_training.csv`) are excluded from Git (`< 15 MB` repo). Follow these steps on the presentation laptop before class:

### 1. Prerequisites
* **Python 3.11 or 3.12**
* **Git**
* Internet access for initial package install, model bootstrap, and Supabase sync

### 2. Clone the Verified Safe Tag & Install Dependencies
```bash
git clone --branch v2.0-safe https://github.com/I-Mn/bandung-traffic.git
cd bandung-traffic

# Optional: create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure `.env` (Supabase Only)
Copy `.env.example` to `.env` and fill in your Supabase credentials (`TOMTOM_API_KEY` is **not** needed on the presentation laptop):

```bash
cp .env.example .env
```

```env
TOMTOM_API_KEY=
SUPABASE_URL=https://your-project-id.supabase.co
SUPABASE_KEY=sb_secret_your_secret_key_here
```

### 4. Rebuild Datasets & Trained Models Locally
Run the deterministic bootstrap script once (~45?90 seconds) to regenerate identical datasets and `.joblib` models:

```bash
python bootstrap_models.py
```

### 5. Launch & Pre-Cache Cloud Snapshots
```bash
streamlit run app_forecast.py
```

* **Before Class:** Open the dashboard once while online so `app_forecast.py` automatically downloads all snapshots collected by the home laptop from **Supabase** and caches them to `data/traffic_snapshots.csv`.
* **During Presentation:** Click **?? Sync Cloud** in the top-right bar if classroom Wi-Fi is available to pull the latest 15-minute batch. If classroom Wi-Fi is unavailable, the dashboard and **Simulasi Demo** (`pages/4_Simulasi_Demo.py`) run 100% offline from the cached CSV and local models.

---

## Operational Rules

* **Never Run Two Collectors:** Do **not** run or schedule `scripts/collect_traffic_expanded.py` on the presentation laptop; keep it running exclusively on the home laptop.
* **Verification:** Run `python -m unittest discover -s tests -v` to confirm all 56 tests pass.
