# AGENTS.md — Bandung Raya Traffic Forecasting (Presentation & Multi-Device Guide)

## 1. Mission on a Secondary / Presentation Device
Set up, verify, and run the Streamlit traffic forecasting system (`app_forecast.py`) for presentation without duplicating background API collectors or committing large/secret files.

## 2. Hard Constraints (Do Not Violate)
- **NEVER run or schedule `scripts/collect_traffic_expanded.py` here:** The primary machine already runs the 15-minute TomTom + Open-Meteo + Supabase collector. A second collector will double TomTom API quota usage.
- **Keep page renders offline-safe:** `tests/test_traffic_geometry.py` mocks `requests.Session.request` to fail if `app_forecast.py` makes any HTTP call on render. Never add network calls inside `load_snapshot_history()` when `data/traffic_snapshots.csv` already exists.
- **Supabase `sb_secret_...` headers:** `SUPABASE_KEY` is a new non-JWT secret key. Keep `build_supabase_headers()` in `supabase_sync.py` sending `apikey` without `Authorization: Bearer`.
- **Keep Git clean:** Never stage `.env`, `models/*.joblib`, `data/traffic_snapshots.csv`, or `data/synthetic_*_training.csv`. Safe rollback tag: `v2.0-safe`.

## 3. Step-by-Step Setup & Verification Sequence
Execute and verify these steps in order when asked to set up or check this repo:
1. **Python & Dependencies:** Verify Python 3.11 or 3.12 (`python --version`). Create/activate a virtual environment if needed and run:
   `pip install -r requirements.txt`
2. **Check `.env` Secrets:** Verify `.env` exists (copy from `.env.example` if missing). Confirm `SUPABASE_URL` and `SUPABASE_KEY` (`sb_secret_...`) are populated with real values—if missing or still placeholders, stop and ask the user to paste them (`TOMTOM_API_KEY` is optional on this device).
3. **Bootstrap Models & Synthetic Data:** Check for `models/traffic_multi_horizon_forecaster_16roads.joblib`, `models/date_traffic_forecaster_16roads.joblib`, and `models/congestion_duration_forecaster.joblib`. If any are missing (or fail to load due to `scikit-learn` version mismatch), run:
   `python bootstrap_models.py --force`
4. **Verify Test Suite:** Run `python -m unittest discover -s tests -v` and confirm all 56 tests pass.
5. **Run Dashboard & Sync Cloud Data:** Launch `streamlit run app_forecast.py`. Confirm `data/traffic_snapshots.csv` populates from Supabase automatically on first launch (or via the `☁️ Sync Cloud` button) and verify `pages/4_Simulasi_Demo.py` switches presets without errors.

## 4. Presentation Flow Reference
- `app_forecast.py`: Live 16-corridor map, 15–180 min forecast, date/event forecast, and experimental congestion duration (5 pilot roads).
- `pages/4_Simulasi_Demo.py`: Offline scenario simulator with 4 presets (use this to demonstrate severe rain/congestion responses regardless of live road conditions).
- `pages/2_Validasi_Model.py`: Chronological synthetic validation comparing `v2` (16 corridors) vs. `v1` (5 corridors).
