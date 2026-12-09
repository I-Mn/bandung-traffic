# Forecast model road compatibility

## Audit result

The three saved forecasting artifacts currently contain learned `segment_id`
categories for these five pilot roads only:

- `djunjunan` — Dr. Djunjunan
- `buahbatu` — Buah Batu
- `setiabudi` — Dr. Setiabudi
- `amir_machmud` — Amir Machmud
- `cibiru` — Jalan Cibiru

This list was checked against the categorical encoder categories in
`traffic_multi_horizon_forecaster.joblib`,
`date_traffic_forecaster.joblib`, and
`congestion_duration_forecaster.joblib`, as well as the road-selection logic in
`app_forecast.py` and `date_forecaster.py`.

| Prediction type | Current road coverage | Current behavior |
| --- | --- | --- |
| Short-term multi-horizon | The five pilot roads above | `app_forecast.py` filters snapshots and iterates only those five IDs. |
| Date-based | The five pilot roads above | The date forecast form uses the five IDs in `date_forecaster.SEGMENTS`. |
| Congestion remaining-duration | The five pilot roads above are the only learned road categories | The inference helper does not reject unknown IDs, and the saved encoder ignores unknown categories. Its current call sites are the held-out inference audit and tests, not the live `app_forecast.py` page. Do not treat output for an unseen ID as supported. |

The 11 additional locations in `data/duration_monitoring_roads.csv` are
monitoring-only for now:

`soekarno_hatta_kopo`, `ir_djuanda`, `kolonel_masturi`,
`kerkof`, `tol_padalarang`, `ciparay_kertasari`, `banjaran_pangalengan`,
`cicalengka`, `jatinangor`, `bandung_sumedang`, and `pamulihan`.

The collector only appends live observations; it does not load models or make
predictions. Before a future UI or inference integration uses additional roads,
add an explicit trained-road compatibility check and establish suitable model
training/evaluation coverage. `OneHotEncoder(handle_unknown="ignore")` allows
the current pipelines to accept unseen IDs, but does not make those predictions
road-specific or validated.
