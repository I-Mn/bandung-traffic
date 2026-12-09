# AGENTS.md ? Bandung Raya Traffic Forecasting (Presentation & Multi-Device Guide)

## 1. Deployment Context (Two-Device Split)
- **Device A (Primary Collector ? Home Laptop):** Remains plugged in at home running `scripts/collect_traffic_expanded.py` every 15 minutes via Windows Task Scheduler and pushing snapshots to Supabase.
- **Device B (Presentation Laptop ? Friend's Laptop):** Used exclusively for running the Streamlit dashboard (`app_forecast.py`) and interactive demo (`pages/4_Simulasi_Demo.py`).

## 2. Hard Constraints (Do Not Violate)
- **NEVER run or schedule `scripts/collect_traffic_expanded.py` on Device B:** Doing so doubles TomTom API quota usage. `TOMTOM_API_KEY` is intentionally omitted on Device B.
- **Keep page renders offline-safe:** `tests/test_traffic_geometry.py` mocks `requests.Session.request` to fail if `app_forecast.py` makes any HTTP call on normal render. Never add unconditional network calls inside `load_snapshot_history()` when `data/traffic_snapshots.csv` already exists.
- **Supabase `sb_secret_...` headers:** `SUPABASE_KEY` uses the non-JWT `sb_secret_...` format. Keep `build_supabase_headers()` in `supabase_sync.py` sending `apikey` without `Authorization: Bearer`.
- **Keep Git clean:** Never stage `.env`, `models/*.joblib`, `data/traffic_snapshots.csv`, or `data/synthetic_*_training.csv`. Verified rollback tag: `v2.0-safe`.

## 3. Setup & Pre-Presentation Checklist for Device B
Execute and verify these steps in order when setting up or checking the presentation laptop:
1. **Python & Dependencies:** Verify Python 3.11 or 3.12 (`python --version`), activate `.venv` if used, and run:
   `pip install -r requirements.txt`
2. **Check `.env` (Supabase Only):** Verify `.env` exists (copied from `.env.example`) and has non-placeholder values for `SUPABASE_URL` and `SUPABASE_KEY` (`sb_secret_...`). If missing, stop and ask the user to paste those two values (`TOMTOM_API_KEY` can remain empty).
3. **Bootstrap Models & Synthetic Data:** Check for `models/traffic_multi_horizon_forecaster_16roads.joblib`, `models/date_traffic_forecaster_16roads.joblib`, and `models/congestion_duration_forecaster.joblib`. If missing or incompatible with local `scikit-learn`, run:
   `python bootstrap_models.py --force`
4. **Verify Test Suite:** Run `python -m unittest discover -s tests -v` and confirm all 56 tests pass.
5. **Pre-Cache Cloud Data & Verify Demo Pages:** Launch `streamlit run app_forecast.py` while online so `data/traffic_snapshots.csv` populates from Supabase (or click `?? Sync Cloud`). Confirm `pages/4_Simulasi_Demo.py` switches all 4 presets cleanly so the app is also 100% offline-ready if classroom Wi-Fi drops.

## 4. Presentation Flow Reference
- `app_forecast.py`: Live 16-corridor map, 15?180 min forecast, date/event forecast, and experimental congestion duration (5 pilot roads).
- `pages/4_Simulasi_Demo.py`: Offline scenario simulator with 4 presets (use this to demonstrate severe rain/congestion responses regardless of live road conditions).
- `pages/2_Validasi_Model.py`: Chronological synthetic validation comparing `v2` (16 corridors) vs. `v1` (5 corridors).
