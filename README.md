# Bandung Raya Traffic Forecasting & Monitoring System

Interactive traffic monitoring, multi-horizon forecasting, and scenario simulation dashboard covering **16 key corridors across Bandung Raya** (Bandung City, Cimahi, Bandung Regency, West Bandung, and Jatinangor–Sumedang).

---

## System Overview

* **Live Telemetry & Map (`app_forecast.py`)**: Displays real-time traffic speed ratios, Open-Meteo weather context, and road geometries across 16 corridors, backed by local CSV storage and **Supabase** cloud synchronization.
* **Three Forecasting Models**:
  1. **Short-Term Multi-Horizon (`15–180 min`)**: Multi-output Random Forest predicting speed ratios across 12 horizons for all 16 corridors.
  2. **Date-Based Forecasting**: Random Forest predicting corridor speed ratios for any target date/hour using calendar holidays, weather forecasts/climatology, and local events across all 16 corridors.
  3. **Congestion Remaining-Duration *(Experimental)***: Random Forest estimating minutes until recovery (`speed_ratio >= 0.85`) for the 5 pilot corridors (`djunjunan`, `buahbatu`, `setiabudi`, `amir_machmud`, `cibiru`).
* **Model Validation (`pages/2_Validasi_Model.py`)**: Chronological synthetic evaluation benchmarks with a toggle between **v2 (16 Corridors)** and **v1 (5-Corridor Baseline)**.
* **Model Lab (`pages/3_Model_Lab.py`)**: Residual diagnostics, subgroup metrics, and real-data replay inspection.
* **Interactive Presentation Simulator (`pages/4_Simulasi_Demo.py`)**: Offline scenario testing with presets (*Heavy Rain + Rush Hour*, *45-Minute Prolonged Congestion*, *Weekend + Major Local Event*, and *Normal Free-Flow*).

---

## Setup on a Second Device

Because trained Random Forest binaries (`models/*.joblib`, ~2 GB) and regenerable synthetic training datasets (`data/synthetic_*_training.csv`) are excluded from Git to keep the repository lightweight (`< 15 MB`), follow these steps on any secondary laptop:

### 1. Prerequisites
* **Python 3.11 or 3.12**
* **Git**
* Internet connection (for initial package installation, deterministic model bootstrap, and Supabase sync)

### 2. Clone the Repository & Install Dependencies
```bash
git clone <YOUR_GITHUB_REPO_URL>
cd probstat

# Optional: create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
3. Configure Environment Variables (.env)
Copy .env.example to .env and fill in your credentials (do not commit .env to Git):

Bash
cp .env.example .env
Edit .env:

Cuplikan kode
# Required only if running the live collector on this device
TOMTOM_API_KEY=your_tomtom_api_key_here

# Required to sync live traffic_snapshots from the primary device
SUPABASE_URL=[https://your-project-id.supabase.co](https://your-project-id.supabase.co)
SUPABASE_KEY=sb_secret_your_secret_key_here
4. Rebuild Datasets & Trained Models Locally
Run the deterministic bootstrap script once. Using fixed random seeds, it regenerates the synthetic datasets and trains the exact same .joblib models locally (~45–90 seconds):

Bash
python bootstrap_models.py
(Use python bootstrap_models.py --force if you ever want to overwrite existing local model files.)

5. Launch the Dashboard
Bash
streamlit run app_forecast.py
Automatic Cloud Sync on First Launch: Because data/traffic_snapshots.csv is not tracked in Git, app_forecast.py will automatically fetch all historical snapshots collected by your primary laptop from Supabase and cache them locally.

Manual Refresh During Demo: Use ↻ Muat ulang to reload the local cache without network calls, or ☁️ Sync Cloud in the top-right bar to pull the latest snapshots uploaded by your primary device.

Multi-Device Operation Notes
Avoid Running Two Collectors Simultaneously: Keep the 15-minute background collector (scripts/collect_traffic_expanded.py) active on only one laptop at a time so you do not double your TomTom API quota usage. On the presentation/secondary laptop, simply run the Streamlit dashboard and use ☁️ Sync Cloud to view fresh data.

Offline Demo Safety: Once bootstrap_models.py has run and Supabase has synced data/traffic_snapshots.csv once, the entire dashboard—including pages/4_Simulasi_Demo.py—can run completely offline if presentation Wi-Fi drops.

Verification
To verify the installation and test suite on the second device:

Bash
python -m unittest discover -s tests -v
