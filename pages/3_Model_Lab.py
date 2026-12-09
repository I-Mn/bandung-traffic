"""Internal research diagnostics for the Bandung Raya forecasting models."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from model_lab_utils import (
    episode_balanced_metrics,
    grouped_regression_metrics,
    regression_metrics,
    validate_prediction_schema,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"

FILES = {
    "multi_dataset": DATA / "synthetic_traffic_multi_horizon_training.csv",
    "multi_predictions": DATA / "multi_horizon_forecast_test_predictions.csv",
    "multi_evaluation": DATA / "multi_horizon_forecast_evaluation.json",
    "multi_model": MODELS / "traffic_multi_horizon_forecaster.joblib",
    "date_dataset": DATA / "synthetic_date_training.csv",
    "date_predictions": DATA / "date_forecast_test_predictions.csv",
    "date_evaluation": DATA / "date_forecast_evaluation.json",
    "date_model": MODELS / "date_traffic_forecaster.joblib",
    "duration_dataset": DATA / "synthetic_congestion_duration_training.csv",
    "duration_episodes": DATA / "synthetic_congestion_episodes.csv",
    "duration_predictions": DATA / "congestion_duration_test_predictions.csv",
    "duration_evaluation": DATA / "congestion_duration_evaluation.json",
    "duration_audit": DATA / "congestion_duration_inference_audit.csv",
    "duration_model": MODELS / "congestion_duration_forecaster.joblib",
    "snapshots": DATA / "traffic_snapshots.csv",
}

MULTI_FEATURES = [
    "segment_id",
    "free_flow_speed",
    "current_speed",
    "current_speed_ratio",
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "is_weekend",
    "temperature",
    "humidity",
    "precipitation",
    "wind_speed",
]

DATE_FEATURES = [
    "segment_id",
    "free_flow_speed",
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
    "is_national_holiday",
    "is_joint_leave",
    "is_pre_holiday",
    "is_post_holiday",
    "is_long_weekend",
    "temperature",
    "humidity",
    "precipitation",
    "rain_probability",
    "wind_speed",
    "event_nearby",
    "event_scale",
    "event_distance_km",
    "event_impact",
]

DURATION_FEATURES = [
    "segment_id",
    "current_speed_ratio",
    "current_speed",
    "free_flow_speed",
    "elapsed_congestion_minutes",
    "speed_ratio_change_15m",
    "speed_ratio_change_30m",
    "has_15m_history",
    "has_30m_history",
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "is_weekend",
    "temperature",
    "humidity",
    "precipitation",
    "wind_speed",
]

MODEL_SPECS = [
    {
        "label": "Short-term multi-horizon",
        "dataset": "multi_dataset",
        "predictions": "multi_predictions",
        "evaluation": "multi_evaluation",
        "model": "multi_model",
    },
    {
        "label": "Date-based",
        "dataset": "date_dataset",
        "predictions": "date_predictions",
        "evaluation": "date_evaluation",
        "model": "date_model",
    },
    {
        "label": "Congestion duration",
        "dataset": "duration_dataset",
        "predictions": "duration_predictions",
        "evaluation": "duration_evaluation",
        "model": "duration_model",
    },
]


@st.cache_data(show_spinner=False)
def read_csv_cached(path_string, modified):
    path = Path(path_string)
    if not path.exists():
        return None, "File not found."
    try:
        return pd.read_csv(path), None
    except (OSError, pd.errors.ParserError, UnicodeDecodeError, ValueError) as error:
        return None, str(error)


@st.cache_data(show_spinner=False)
def read_json_cached(path_string, modified):
    path = Path(path_string)
    if not path.exists():
        return None, "File not found."
    try:
        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        if not isinstance(payload, dict):
            return None, "JSON root must be an object."
        return payload, None
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as error:
        return None, str(error)


@st.cache_resource(show_spinner="Loading existing model artifact...")
def load_model_cached(path_string, modified):
    return joblib.load(path_string)


def file_version(path):
    return path.stat().st_mtime_ns if path.exists() else -1


def csv_data(key):
    path = FILES[key]
    return read_csv_cached(str(path), file_version(path))


def json_data(key):
    path = FILES[key]
    return read_json_cached(str(path), file_version(path))


def load_model(key):
    path = FILES[key]
    if not path.exists():
        return None, f"Model artifact not found: {path.name}"
    try:
        return load_model_cached(str(path), file_version(path)), None
    except (OSError, ValueError, EOFError, ImportError, AttributeError) as error:
        return None, f"Could not load {path.name}: {error}"


def show_load_error(label, error):
    if error:
        st.warning(f"{label}: {error}")


def as_numeric(frame, column):
    if column not in frame:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce")


def parse_timestamps(frame, column):
    if column not in frame:
        return pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
    return pd.to_datetime(frame[column], utc=True, errors="coerce")


def metric_table(actual, model_prediction, baseline_prediction=None):
    rows = [
        {"Model": "Random Forest", **regression_metrics(actual, model_prediction)}
    ]
    if baseline_prediction is not None:
        rows.append({
            "Model": "Baseline",
            **regression_metrics(actual, baseline_prediction),
        })
    return pd.DataFrame(rows)


def display_metrics(frame, actual, prediction, baseline=None, duration=False):
    if frame.empty:
        st.info("No test observations are available.")
        return
    table = metric_table(
        frame[actual],
        frame[prediction],
        frame[baseline] if baseline else None,
    )
    if duration:
        st.caption("Duration metrics are shown in minutes.")
    st.dataframe(
        table.style.format({
            "MAE": "{:.4f}",
            "RMSE": "{:.4f}",
            "R2": "{:.4f}",
            "bias": "{:.4f}",
            "median_absolute_error": "{:.4f}",
            "p90_absolute_error": "{:.4f}",
        }, na_rep="N/A"),
        hide_index=True,
        use_container_width=True,
    )


def display_prediction_scatter(frame, actual, prediction, baseline=None):
    chart = pd.DataFrame({
        "Actual": pd.to_numeric(frame[actual], errors="coerce"),
        "Random Forest": pd.to_numeric(frame[prediction], errors="coerce"),
    }).dropna()
    if not chart.empty:
        st.markdown("#### Actual vs Random Forest prediction")
        st.scatter_chart(chart, x="Actual", y="Random Forest")
    if baseline:
        baseline_chart = pd.DataFrame({
            "Actual": pd.to_numeric(frame[actual], errors="coerce"),
            baseline: pd.to_numeric(frame[baseline], errors="coerce"),
        }).dropna()
        if not baseline_chart.empty:
            st.markdown(f"#### Actual vs {baseline.replace('_', ' ')}")
            st.scatter_chart(baseline_chart, x="Actual", y=baseline)


def display_subgroup_table(table, group_label):
    st.dataframe(table, hide_index=True, use_container_width=True)
    if (
        not table.empty
        and "observations" in table
        and (pd.to_numeric(table["observations"], errors="coerce") < 30).any()
    ):
        st.warning(
            f"At least one {group_label} subgroup has fewer than 30 observations; "
            "interpret its metrics cautiously."
        )


def selected_test_index(frame, key):
    return int(st.number_input(
        "Test observation row (0-based)",
        min_value=0,
        max_value=max(0, len(frame) - 1),
        value=0,
        step=1,
        key=key,
    ))


def scenario_feature_controls(
    source,
    features,
    selectable_features,
    roads,
    key_prefix,
):
    """Offer one controlled feature variation for an existing test row."""
    feature = st.selectbox(
        "Feature to vary",
        selectable_features,
        key=f"{key_prefix}_feature",
    )
    scenario = source.copy()

    if feature == "segment_id":
        chosen = st.selectbox(
            "Scenario road",
            roads,
            index=roads.index(source["segment_id"])
            if source["segment_id"] in roads else 0,
            key=f"{key_prefix}_road",
        )
        scenario.loc[:, "segment_id"] = chosen
        road_rows = features[features["segment_id"] == chosen]
        if not road_rows.empty and "free_flow_speed" in scenario:
            scenario.loc[:, "free_flow_speed"] = float(
                pd.to_numeric(road_rows["free_flow_speed"], errors="coerce").median()
            )
            if "current_speed_ratio" in scenario and "current_speed" in scenario:
                scenario.loc[:, "current_speed"] = (
                    scenario["current_speed_ratio"].iloc[0]
                    * scenario["free_flow_speed"].iloc[0]
                )
        return scenario, f"Road set to {chosen}"

    if feature == "hour_of_day":
        default_hour = source.attrs.get(
            "scenario_hour",
            int(source["hour"].iloc[0]) if "hour" in source else 0,
        )
        hour = st.slider(
            "Scenario hour (local, 0–23)",
            0,
            23,
            int(default_hour) % 24,
            key=f"{key_prefix}_hour",
        )
        angle = 2 * np.pi * hour / 24
        scenario.loc[:, "hour_sin"] = np.sin(angle)
        scenario.loc[:, "hour_cos"] = np.cos(angle)
        if "hour" in scenario:
            scenario.loc[:, "hour"] = hour
        return scenario, f"Hour set to {hour:02d}:00"

    minimum = float(pd.to_numeric(features[feature], errors="coerce").min())
    maximum = float(pd.to_numeric(features[feature], errors="coerce").max())
    span = maximum - minimum
    slider_min = minimum - span * 0.1 if span else minimum - 1.0
    slider_max = maximum + span * 0.1 if span else maximum + 1.0
    original = float(source[feature].iloc[0])
    start = min(max(original, slider_min), slider_max)
    step = max((slider_max - slider_min) / 1000, 0.001)
    value = st.slider(
        f"Scenario value for {feature}",
        min_value=float(slider_min),
        max_value=float(slider_max),
        value=float(start),
        step=float(step),
        key=f"{key_prefix}_value",
    )
    scenario.loc[:, feature] = value
    if feature == "current_speed_ratio" and "current_speed" in scenario:
        scenario.loc[:, "current_speed"] = (
            value * scenario["free_flow_speed"].iloc[0]
        )
    return scenario, f"{feature} set to {value:.4f}"


def run_scenario(model_key, model_features, original, scenario, saved_prediction=None):
    model, error = load_model(model_key)
    if error:
        st.error(error)
        return
    try:
        baseline = float(model.predict(original[model_features])[0])
        modified = float(model.predict(scenario[model_features])[0])
    except (ValueError, KeyError, TypeError) as error:
        st.error(f"Scenario prediction failed: {error}")
        return
    left, right = st.columns(2)
    left.metric("Baseline model output", f"{baseline:.4f}")
    right.metric("Modified scenario output", f"{modified:.4f}", f"{modified - baseline:+.4f}")
    if saved_prediction is not None:
        st.caption(
            f"Saved test prediction for this row: {float(saved_prediction):.4f}. "
            "Model and scenario outputs use the existing saved artifact."
        )
    st.warning(
        "Sensitivity/scenario experiment only; this is not an accuracy test. "
        "No monotonic relationship is assumed."
    )


def render_overview():
    st.header("Experiment overview")
    records = []
    for spec in MODEL_SPECS:
        dataset, dataset_error = csv_data(spec["dataset"])
        predictions, prediction_error = csv_data(spec["predictions"])
        evaluation, evaluation_error = json_data(spec["evaluation"])
        artifact = FILES[spec["model"]]
        if dataset is not None and "timestamp" in dataset:
            train_time = parse_timestamps(dataset, "timestamp").dropna()
            train_range = (
                f"{train_time.min()} to {train_time.max()}"
                if not train_time.empty else "Unavailable"
            )
            road_count = (
                dataset["segment_id"].nunique()
                if "segment_id" in dataset else "Unavailable"
            )
            dataset_count = len(dataset)
        else:
            train_range = "Unavailable"
            road_count = "Unavailable"
            dataset_count = "Unavailable"
        if predictions is not None and "timestamp" in predictions:
            test_time = parse_timestamps(predictions, "timestamp").dropna()
            test_range = (
                f"{test_time.min()} to {test_time.max()}"
                if not test_time.empty else "Unavailable"
            )
            test_count = len(predictions)
            test_road_count = (
                predictions["segment_id"].nunique()
                if "segment_id" in predictions else "Unavailable"
            )
        else:
            test_range = "Unavailable"
            test_count = "Unavailable"
            test_road_count = "Unavailable"
        records.append({
            "Model": spec["label"],
            "Dataset type": (
                evaluation.get(
                    "dataset_type",
                    "Synthetic" if evaluation.get("synthetic_training_data") else "Unknown",
                )
                if evaluation else "Unknown"
            ),
            "Split strategy": (
                evaluation.get("split_method", "Not recorded")
                if evaluation else "Not recorded"
            ),
            "Model artifact": "Available" if artifact.exists() else "Missing",
            "Training dataset": (
                f"Available ({dataset_count:,})"
                if isinstance(dataset_count, int) else "Missing/invalid"
            ),
            "Test predictions": (
                f"Available ({test_count:,})"
                if isinstance(test_count, int) else "Missing/invalid"
            ),
            "Evaluation JSON": "Available" if evaluation is not None else "Missing/invalid",
            "Training roads": road_count,
            "Test roads": test_road_count,
            "Training range (UTC)": train_range,
            "Test range (UTC)": test_range,
            "Training timestamp": (
                evaluation.get("trained_at")
                if evaluation and evaluation.get("trained_at")
                else (
                    "Not recorded; model artifact modified "
                    f"{pd.Timestamp(artifact.stat().st_mtime, unit='s', tz='UTC')}"
                    if artifact.exists() else "Not recorded"
                )
            ),
        })
        for label, error in [
            ("Training dataset", dataset_error),
            ("Test prediction file", prediction_error),
            ("Evaluation file", evaluation_error),
        ]:
            if error and error != "File not found.":
                st.warning(f"{spec['label']} — {label}: {error}")

    st.dataframe(pd.DataFrame(records), hide_index=True, use_container_width=True)
    st.warning(
        "All three models were trained and evaluated using synthetic data. "
        "Current performance figures do not establish real-world traffic accuracy."
    )


def render_multi_diagnostics():
    st.header("Short-term multi-horizon diagnostics")
    predictions, error = csv_data("multi_predictions")
    training, training_error = csv_data("multi_dataset")
    evaluation, evaluation_error = json_data("multi_evaluation")
    show_load_error("Test predictions unavailable", error)
    show_load_error("Training dataset unavailable", training_error)
    show_load_error("Evaluation metadata unavailable", evaluation_error)
    if predictions is None:
        return
    if predictions.empty:
        st.info("The short-term test prediction file contains no observations.")
        return

    horizons = sorted(
        int(column.removeprefix("target_speed_ratio_").removesuffix("m"))
        for column in predictions.columns
        if column.startswith("target_speed_ratio_") and column.endswith("m")
    )
    if not horizons:
        st.error("No target_speed_ratio_{horizon}m columns were found.")
        return
    horizon = st.selectbox("Forecast horizon (minutes)", horizons)
    actual = f"target_speed_ratio_{horizon}m"
    predicted = f"random_forest_prediction_{horizon}m"
    baseline = f"persistence_prediction_{horizon}m"
    missing = validate_prediction_schema(
        predictions,
        ["timestamp", "segment_id", "current_speed_ratio", actual, predicted, baseline],
    )
    if missing:
        st.error(f"Test prediction schema is missing: {', '.join(missing)}")
        return

    display_metrics(predictions, actual, predicted, baseline)
    display_prediction_scatter(predictions, actual, predicted, baseline)
    rf_metrics = regression_metrics(predictions[actual], predictions[predicted])
    baseline_metrics = regression_metrics(predictions[actual], predictions[baseline])
    if rf_metrics["MAE"] is not None and baseline_metrics["MAE"] is not None:
        improvement = (
            (baseline_metrics["MAE"] - rf_metrics["MAE"])
            / baseline_metrics["MAE"] * 100
            if baseline_metrics["MAE"] > 0 else None
        )
        st.metric(
            "MAE change vs persistence",
            f"{improvement:+.2f}%" if improvement is not None else "N/A",
            help="Positive means lower MAE than persistence; this is error reduction, not accuracy.",
        )

    with st.expander("Road comparison"):
        roads = grouped_regression_metrics(
            predictions.assign(
                _rf_error=(predictions[actual] - predictions[predicted]).abs(),
                _base_error=(predictions[actual] - predictions[baseline]).abs(),
            ),
            "segment_id",
            actual,
            predicted,
        )
        baseline_by_road = grouped_regression_metrics(
            predictions, "segment_id", actual, baseline
        ).set_index("segment_id")
        if not roads.empty:
            roads["baseline_MAE"] = roads["segment_id"].map(
                baseline_by_road["MAE"]
            )
            roads["MAE improvement (%)"] = np.where(
                roads["baseline_MAE"] > 0,
                (roads["baseline_MAE"] - roads["MAE"])
                / roads["baseline_MAE"] * 100,
                np.nan,
            )
            display_subgroup_table(
                roads.sort_values("MAE", ascending=False), "road"
            )
            worst = roads.loc[roads["MAE"].idxmax()]
            least_benefit = roads.loc[
                roads["MAE improvement (%)"].idxmin()
            ]
            st.write(
                f"Worst RF MAE: **{worst['segment_id']}** ({worst['MAE']:.4f}); "
                f"least RF benefit vs persistence: **{least_benefit['segment_id']}** "
                f"({least_benefit['MAE improvement (%)']:.2f}%)."
            )
        selected_road = st.selectbox(
            "Road detail",
            sorted(predictions["segment_id"].dropna().unique()),
            key="multi_road_detail",
        )
        road_frame = predictions[predictions["segment_id"] == selected_road]
        display_metrics(road_frame, actual, predicted, baseline)

    analysis = predictions.copy()
    analysis["timestamp"] = parse_timestamps(analysis, "timestamp").dt.tz_convert(
        "Asia/Jakarta"
    )
    analysis["_hour"] = analysis["timestamp"].dt.hour
    analysis["_period"] = np.select(
        [
            analysis["_hour"].between(6, 10),
            analysis["_hour"].between(11, 15),
            analysis["_hour"].between(16, 19),
        ],
        ["Morning", "Midday", "Evening"],
        default="Night",
    )
    analysis["_speed_ratio"] = as_numeric(analysis, "current_speed_ratio")
    analysis["_error"] = (
        as_numeric(analysis, actual) - as_numeric(analysis, predicted)
    )
    st.markdown("### Residual analysis")
    residual = analysis["_error"].dropna()
    if residual.empty:
        st.info("No valid residual values are available.")
    else:
        counts, edges = np.histogram(residual, bins=min(30, max(5, len(residual) // 10)))
        histogram = pd.Series(
            counts,
            index=[f"{edges[i]:.3f}–{edges[i + 1]:.3f}" for i in range(len(counts))],
            name="Observations",
        )
        st.bar_chart(histogram)
        st.dataframe(pd.DataFrame([{
            "observations": len(residual),
            "mean signed error / bias": residual.mean(),
            "median absolute error": residual.abs().median(),
            "90th percentile absolute error": residual.abs().quantile(0.90),
        }]), hide_index=True, use_container_width=True)
        worst_cases = analysis.assign(
            _absolute_error=analysis["_error"].abs()
        ).nlargest(20, "_absolute_error")
        st.markdown("#### Largest absolute errors")
        st.dataframe(
            worst_cases[[
                "timestamp", "segment_id", actual, predicted,
                "current_speed_ratio", "_error", "_absolute_error",
            ]],
            hide_index=True,
            use_container_width=True,
        )

    st.markdown("### Time and traffic-condition analysis")
    road_options = sorted(analysis["segment_id"].dropna().unique())
    selected_roads = st.multiselect(
        "Road filter",
        road_options,
        default=road_options,
        key="multi_condition_roads",
    )
    hour_range = st.slider(
        "Local hour filter",
        0,
        23,
        (0, 23),
        key="multi_condition_hours",
    )
    observed_speed = analysis["_speed_ratio"].replace(
        [np.inf, -np.inf], np.nan
    ).dropna()
    if observed_speed.empty:
        st.info("Current speed-ratio values are unavailable for condition filtering.")
        filtered = analysis.iloc[0:0].copy()
    else:
        observed_min = float(observed_speed.min())
        observed_max = float(observed_speed.max())
        if observed_min < observed_max:
            speed_range = st.slider(
                "Current speed-ratio range",
                min_value=observed_min,
                max_value=observed_max,
                value=(observed_min, observed_max),
                key="multi_condition_speed",
            )
        else:
            speed_range = (observed_min, observed_max)
            st.caption("The observed current speed ratio is constant; range filtering is fixed.")
        filtered = analysis[
            analysis["segment_id"].isin(selected_roads)
            & analysis["_hour"].between(hour_range[0], hour_range[1])
            & analysis["_speed_ratio"].between(speed_range[0], speed_range[1])
        ].copy()
    st.caption(
        f"Filtered observations: {len(filtered):,}. Speed groups below/above "
        "the cutoff are derived from this test data; the cutoff is user-selected."
    )
    if not filtered.empty:
        filtered_speed = filtered["_speed_ratio"].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()
        cutoff_default = float(filtered_speed.median())
        speed_min = float(filtered_speed.min())
        speed_max = float(filtered_speed.max())
        if speed_min < speed_max:
            cutoff = st.slider(
                "Lower-speed / higher-speed cutoff (current speed ratio)",
                min_value=speed_min,
                max_value=speed_max,
                value=cutoff_default,
                key="multi_speed_cutoff",
            )
        else:
            cutoff = speed_min
            st.caption("The filtered current speed ratio is constant; no speed split is possible.")
        filtered["_speed_group"] = np.where(
            filtered["_speed_ratio"] < cutoff, "Lower speed", "Higher speed"
        )
        period_metrics = grouped_regression_metrics(
            filtered.assign(**{actual: filtered[actual], predicted: filtered[predicted]}),
            "_period",
            actual,
            predicted,
        )
        speed_metrics = grouped_regression_metrics(
            filtered, "_speed_group", actual, predicted
        )
        st.write("Error by local time period")
        display_subgroup_table(period_metrics, "time-period")
        st.write("Error by observed speed-ratio group")
        display_subgroup_table(speed_metrics, "speed-ratio")

    with st.expander("Controlled scenario testing"):
        if training is None:
            st.info("Training features are unavailable; scenario testing cannot run.")
        elif validate_prediction_schema(training, ["timestamp", *MULTI_FEATURES]):
            st.warning("Training feature schema is incomplete; scenario testing is unavailable.")
        else:
            selected_index = selected_test_index(predictions, "multi_test_row")
            row = predictions.iloc[[selected_index]]
            timestamp = parse_timestamps(row, "timestamp")
            road = row.iloc[0]["segment_id"]
            match = training[
                (training["segment_id"] == road)
                & (parse_timestamps(training, "timestamp") == timestamp.iloc[0])
            ]
            if match.empty:
                st.warning("The selected prediction row has no matching training feature record.")
            else:
                original = match[MULTI_FEATURES].copy()
                original.attrs["scenario_hour"] = int(
                    timestamp.iloc[0].tz_convert("Asia/Jakarta").hour
                )
                control_features = [
                    "current_speed_ratio", "temperature", "precipitation",
                    "hour_of_day", "segment_id",
                ]
                scenario, description = scenario_feature_controls(
                    original,
                    training,
                    control_features,
                    sorted(training["segment_id"].dropna().unique()),
                    "multi_scenario",
                )
                st.caption(description)
                run_scenario(
                    "multi_model", MULTI_FEATURES, original, scenario,
                    row.iloc[0][predicted],
                )


def join_date_context(predictions, training):
    if predictions is None:
        return None
    left = predictions.copy()
    left["_join_timestamp"] = parse_timestamps(predictions, "timestamp")
    if training is None or validate_prediction_schema(
        training, ["timestamp", "segment_id"]
    ):
        return left
    prediction_time = left["_join_timestamp"]
    training_time = parse_timestamps(training, "timestamp")
    right = training.copy()
    left["_join_timestamp"] = prediction_time
    right["_join_timestamp"] = training_time
    context_columns = [
        column for column in [
            "hour", "day_of_week", *DATE_FEATURES, "target_speed_ratio",
        ]
        if column in right.columns and column not in left.columns
    ]
    return left.merge(
        right[["_join_timestamp", "segment_id", *context_columns]].drop_duplicates(
            ["_join_timestamp", "segment_id"]
        ),
        on=["_join_timestamp", "segment_id"],
        how="left",
        validate="many_to_one",
    )


def render_date_diagnostics():
    st.header("Date-based model diagnostics")
    predictions, prediction_error = csv_data("date_predictions")
    training, training_error = csv_data("date_dataset")
    evaluation, evaluation_error = json_data("date_evaluation")
    show_load_error("Test predictions unavailable", prediction_error)
    show_load_error("Training dataset unavailable", training_error)
    show_load_error("Evaluation metadata unavailable", evaluation_error)
    if predictions is None:
        st.info(
            "No date-based prediction artifact is available. The project already "
            "contains a separate test prediction CSV; this page will not regenerate it."
        )
        return
    if predictions.empty:
        st.info("The date-based test prediction file contains no observations.")
        return
    missing = validate_prediction_schema(
        predictions,
        [
            "timestamp", "segment_id", "target_speed_ratio",
            "typical_day_prediction", "random_forest_prediction",
        ],
    )
    if missing:
        st.error(f"Date-based prediction schema is missing: {', '.join(missing)}")
        return
    context = join_date_context(predictions, training)
    if training is None:
        st.warning(
            "Training features are unavailable; test-set metrics are shown, but "
            "weather subgroup analysis and scenario testing may be limited."
        )
    elif validate_prediction_schema(training, ["timestamp", "segment_id", *DATE_FEATURES]):
        st.warning(
            "Training feature schema is incomplete; artifact-based metrics remain "
            "available, but joined feature diagnostics may be limited."
        )
    display_metrics(
        context,
        "target_speed_ratio",
        "random_forest_prediction",
        "typical_day_prediction",
    )
    display_prediction_scatter(
        context,
        "target_speed_ratio",
        "random_forest_prediction",
        "typical_day_prediction",
    )
    st.markdown("### Per-road metrics")
    per_road = grouped_regression_metrics(
        context, "segment_id", "target_speed_ratio", "random_forest_prediction"
    )
    baseline_road = grouped_regression_metrics(
        context, "segment_id", "target_speed_ratio", "typical_day_prediction"
    ).set_index("segment_id")
    if not per_road.empty:
        per_road["typical_day_MAE"] = per_road["segment_id"].map(
            baseline_road["MAE"]
        )
    display_subgroup_table(per_road, "road")

    st.markdown("### Error by observed conditions")
    hour_column = "hour_x" if "hour_x" in context else "hour"
    if hour_column not in context:
        st.warning("Local hour feature is unavailable in the test artifact and training dataset.")
    else:
        context["_local_hour"] = pd.to_numeric(context[hour_column], errors="coerce")
        context["_weekday_type"] = np.where(
            as_numeric(context, "is_weekend") > 0,
            "Weekend",
            "Weekday",
        )
        conditions = [
            ("Local hour", "_local_hour"),
            ("Weekday/weekend", "_weekday_type"),
            ("National holiday", "is_national_holiday"),
            ("Collective leave", "is_joint_leave"),
            ("Event nearby (synthetic)", "event_nearby"),
        ]
        for label, column in conditions:
            if column not in context:
                continue
            st.write(label)
            table = grouped_regression_metrics(
                context, column, "target_speed_ratio", "random_forest_prediction"
            )
            display_subgroup_table(table, label.lower())

        if "precipitation" in context:
            precipitation = as_numeric(context, "precipitation")
            context["_weather_group"] = np.select(
                [
                    precipitation.isna(),
                    precipitation > 0,
                ],
                ["Missing precipitation", "Observed precipitation > 0"],
                default="Observed precipitation = 0",
            )
            st.write("Weather subgroup (based on recorded precipitation)")
            display_subgroup_table(
                grouped_regression_metrics(
                    context, "_weather_group", "target_speed_ratio",
                    "random_forest_prediction",
                ),
                "weather",
            )
        st.caption(
            "Every subgroup table includes its observed sample count. Local-event "
            "subgroups in this dataset are synthetic, not real-world event evidence."
        )

    st.markdown("### Largest errors")
    worst = context.assign(
        absolute_error=(
            as_numeric(context, "target_speed_ratio")
            - as_numeric(context, "random_forest_prediction")
        ).abs()
    ).nlargest(20, "absolute_error")
    worst_columns = [
        column for column in [
            "timestamp", "segment_id", "hour", "target_speed_ratio",
            "random_forest_prediction", "typical_day_prediction", "absolute_error",
        ] if column in worst
    ]
    st.dataframe(
        worst[worst_columns].dropna(axis=1, how="all"),
        hide_index=True,
        use_container_width=True,
    )

    with st.expander("Controlled scenario testing"):
        if training is None:
            st.info("Training features are unavailable; scenario testing cannot run.")
        elif validate_prediction_schema(training, ["timestamp", "segment_id", *DATE_FEATURES]):
            st.warning("Training feature schema is incomplete; scenario testing is unavailable.")
        else:
            selected_index = selected_test_index(context, "date_test_row")
            selected = context.iloc[[selected_index]]
            original = training[
                (training["segment_id"] == selected.iloc[0]["segment_id"])
                & (parse_timestamps(training, "timestamp")
                   == selected.iloc[0]["_join_timestamp"])
            ][DATE_FEATURES]
            if original.empty or validate_prediction_schema(original, DATE_FEATURES):
                st.warning("The selected row does not have a complete compatible feature record.")
            else:
                original.attrs["scenario_hour"] = int(selected.iloc[0]["hour"])
                choices = [
                    "temperature", "precipitation", "hour_of_day", "segment_id",
                ]
                scenario, description = scenario_feature_controls(
                    original,
                    training,
                    choices,
                    sorted(training["segment_id"].dropna().unique()),
                    "date_scenario",
                )
                st.caption(description)
                run_scenario(
                    "date_model",
                    DATE_FEATURES,
                    original,
                    scenario,
                    selected.iloc[0]["random_forest_prediction"],
                )


def render_duration_diagnostics():
    st.header("Congestion remaining-duration diagnostics")
    predictions, prediction_error = csv_data("duration_predictions")
    training, training_error = csv_data("duration_dataset")
    episodes, episode_error = csv_data("duration_episodes")
    evaluation, evaluation_error = json_data("duration_evaluation")
    audit, audit_error = csv_data("duration_audit")
    show_load_error("Test predictions unavailable", prediction_error)
    show_load_error("Training dataset unavailable", training_error)
    show_load_error("Episode file unavailable", episode_error)
    show_load_error("Evaluation metadata unavailable", evaluation_error)
    show_load_error("Inference audit unavailable", audit_error)
    if predictions is None:
        return
    if predictions.empty:
        st.info("The congestion-duration test prediction file contains no observations.")
        return

    actual = "remaining_duration_minutes"
    predicted = "rf_prediction"
    baseline = "road_baseline"
    required = [
        "episode_id", "timestamp", "segment_id", actual, predicted, baseline,
    ]
    missing = validate_prediction_schema(predictions, required)
    if missing:
        st.error(f"Duration prediction schema is missing: {', '.join(missing)}")
        return
    display_metrics(predictions, actual, predicted, baseline, duration=True)
    display_prediction_scatter(predictions, actual, predicted)
    global_metrics = regression_metrics(
        predictions[actual], predictions["global_baseline"]
    ) if "global_baseline" in predictions else None
    if global_metrics is not None:
        st.write("Global-median baseline")
        st.dataframe(
            pd.DataFrame([{"Model": "Global median", **global_metrics}]),
            hide_index=True,
            use_container_width=True,
        )
    st.markdown("### Episode-balanced diagnostics")
    balanced = episode_balanced_metrics(
        predictions, "episode_id", actual, predicted
    )
    baseline_balanced = episode_balanced_metrics(
        predictions, "episode_id", actual, baseline
    )
    st.caption(
        "Observation-weighted metrics give longer episodes more influence. "
        "Episode-balanced metrics weight each episode equally."
    )
    st.dataframe(pd.DataFrame([
        {"Model": "Random Forest", **balanced},
        {"Model": "Road-duration baseline", **baseline_balanced},
    ]), hide_index=True, use_container_width=True)

    st.markdown("### Per-road and per-episode results")
    road_metrics = grouped_regression_metrics(
        predictions, "segment_id", actual, predicted
    )
    display_subgroup_table(road_metrics, "road")
    episode_metrics = grouped_regression_metrics(
        predictions, "episode_id", actual, predicted
    )
    if episodes is not None and "episode_id" in episodes:
        episode_meta = episodes[
            [column for column in [
                "episode_id", "segment_id", "total_duration_minutes", "observations",
            ] if column in episodes]
        ].drop_duplicates("episode_id")
        episode_metrics = episode_metrics.merge(
            episode_meta, on="episode_id", how="left", validate="one_to_one"
        )
    display_subgroup_table(
        episode_metrics.sort_values("MAE", ascending=False), "episode"
    )

    if training is not None:
        missing_context_features = validate_prediction_schema(
            training, ["episode_id", "timestamp", *DURATION_FEATURES]
        )
        if missing_context_features:
            st.warning(
                "Duration training context schema is incomplete; stage analysis "
                "and scenario testing are unavailable. Missing: "
                + ", ".join(missing_context_features)
            )
            training = None

    if training is not None:
        left = predictions.copy()
        right = training.copy()
        left["_join_timestamp"] = parse_timestamps(left, "timestamp")
        right["_join_timestamp"] = parse_timestamps(right, "timestamp")
        context_columns = list(dict.fromkeys(
            column for column in [
                "elapsed_congestion_minutes", *DURATION_FEATURES,
            ]
            if column in right.columns and column not in left.columns
        ))
        context = left.merge(
            right[["episode_id", "_join_timestamp", *context_columns]].drop_duplicates(
                ["episode_id", "_join_timestamp"]
            ),
            on=["episode_id", "_join_timestamp"],
            how="left",
            validate="many_to_one",
        )
        st.markdown("### Error by episode stage")
        if "elapsed_congestion_minutes" in context:
            context["_elapsed_group"] = pd.cut(
                as_numeric(context, "elapsed_congestion_minutes"),
                bins=[-np.inf, 30, 60, 120, np.inf],
                labels=["0–30", "31–60", "61–120", ">120"],
            )
            st.write("Grouped by elapsed congestion duration (minutes)")
            display_subgroup_table(
                grouped_regression_metrics(
                    context, "_elapsed_group", actual, predicted
                ),
                "elapsed-duration",
            )
        context["_remaining_group"] = pd.cut(
            as_numeric(context, actual),
            bins=[-np.inf, 30, 60, 120, np.inf],
            labels=["0–30", "31–60", "61–120", ">120"],
        )
        st.write("Grouped by actual remaining duration (minutes)")
        display_subgroup_table(
            grouped_regression_metrics(
                context, "_remaining_group", actual, predicted
            ),
            "remaining-duration",
        )

    st.markdown("### Inference consistency audit")
    if audit is not None and not audit.empty:
        audit_actual = "actual_minutes"
        audit_prediction = "predicted_minutes"
        if {audit_actual, audit_prediction}.issubset(audit.columns):
            st.dataframe(pd.DataFrame([{
                "Observations replayed": len(audit),
                "MAE (minutes)": regression_metrics(
                    audit[audit_actual], audit[audit_prediction]
                )["MAE"],
                "RMSE (minutes)": regression_metrics(
                    audit[audit_actual], audit[audit_prediction]
                )["RMSE"],
            }]), hide_index=True, use_container_width=True)
        st.warning(
            "This inference audit replays the same held-out synthetic test episodes. "
            "It is a reconstruction-consistency check, not an independent test set "
            "or real-world accuracy validation."
        )
    else:
        st.info("No inference consistency audit artifact is available.")

    with st.expander("Controlled scenario testing using a valid test episode context"):
        if training is None:
            st.info("Training contexts are unavailable; scenario testing cannot run.")
        else:
            available_context = context.dropna(subset=DURATION_FEATURES)
            if available_context.empty:
                st.info("No complete held-out episode contexts are available.")
            else:
                selected_index = selected_test_index(
                    available_context, "duration_test_row"
                )
                selected = available_context.iloc[[selected_index]]
                original = selected[DURATION_FEATURES].copy()
                original.attrs["scenario_hour"] = int(
                    selected.iloc[0]["_join_timestamp"]
                    .tz_convert("Asia/Jakarta").hour
                )
                controls = [
                    "current_speed_ratio", "elapsed_congestion_minutes",
                    "temperature", "precipitation", "hour_of_day", "segment_id",
                ]
                scenario, description = scenario_feature_controls(
                    original,
                    training,
                    controls,
                    sorted(training["segment_id"].dropna().unique()),
                    "duration_scenario",
                )
                st.caption(
                    f"Existing episode: {selected.iloc[0]['episode_id']}. "
                    f"{description}. This does not construct an episode history."
                )
                run_scenario(
                    "duration_model",
                    DURATION_FEATURES,
                    original,
                    scenario,
                    selected.iloc[0][predicted],
                )


def build_runtime_features(snapshots):
    records = snapshots.copy()
    records["_timestamp"] = parse_timestamps(records, "collected_at")
    records["_local_time"] = records["_timestamp"].dt.tz_convert("Asia/Jakarta")
    hour = (
        records["_local_time"].dt.hour
        + records["_local_time"].dt.minute / 60
        + records["_local_time"].dt.second / 3600
    )
    day = records["_local_time"].dt.dayofweek
    records["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    records["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    records["day_of_week_sin"] = np.sin(2 * np.pi * day / 7)
    records["day_of_week_cos"] = np.cos(2 * np.pi * day / 7)
    records["is_weekend"] = np.where(
        day.notna(), (day >= 5).astype(float), np.nan
    )
    records["current_speed_ratio"] = as_numeric(records, "speed_ratio")
    invalid_ratio = records["current_speed_ratio"].isna()
    calculated_ratio = (
        as_numeric(records, "current_speed")
        / as_numeric(records, "free_flow_speed").replace(0, np.nan)
    )
    records.loc[invalid_ratio, "current_speed_ratio"] = calculated_ratio[invalid_ratio]
    return records


def range_comparison(training, runtime, feature_map, valid_rows):
    rows = []
    selected = runtime.loc[valid_rows]
    for feature in feature_map:
        runtime_column = feature_map[feature]
        if feature not in training or runtime_column not in selected:
            continue
        train_values = (
            pd.to_numeric(training[feature], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        runtime_values = (
            pd.to_numeric(selected[runtime_column], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        if train_values.empty or runtime_values.empty:
            continue
        train_min, train_max = float(train_values.min()), float(train_values.max())
        outside = (runtime_values < train_min) | (runtime_values > train_max)
        rows.append({
            "Feature": feature,
            "Training minimum": train_min,
            "Training maximum": train_max,
            "Real-world minimum": float(runtime_values.min()),
            "Real-world maximum": float(runtime_values.max()),
            "Outside training range (%)": float(outside.mean() * 100),
            "Real observations": int(len(runtime_values)),
            "Outside count": int(outside.sum()),
        })
    return pd.DataFrame(rows)


def render_real_input_diagnostics():
    st.header("Real-world runtime input diagnostics")
    st.warning(
        "This section checks data quality and input-range compatibility only. "
        "It is not a model accuracy evaluation."
    )
    snapshots, error = csv_data("snapshots")
    show_load_error("Traffic snapshots unavailable", error)
    if snapshots is None or snapshots.empty:
        return

    required = ["segment_id", "collected_at"]
    missing = validate_prediction_schema(snapshots, required)
    if missing:
        st.error(f"Snapshot schema is missing: {', '.join(missing)}")
        return
    runtime = build_runtime_features(snapshots)
    timestamps = runtime["_timestamp"].dropna()
    duplicate_count = int(
        runtime.duplicated(["segment_id", "_timestamp"]).sum()
    )
    traffic_valid = (
        runtime["traffic_status"].astype(str).str.lower().eq("success")
        if "traffic_status" in runtime else pd.Series(False, index=runtime.index)
    )
    weather_valid = (
        runtime["weather_status"].astype(str).str.lower().eq("success")
        if "weather_status" in runtime else pd.Series(False, index=runtime.index)
    )
    valid_ratios = runtime.loc[
        traffic_valid, "current_speed_ratio"
    ].dropna()
    columns = st.columns(4)
    columns[0].metric("Snapshots", f"{len(runtime):,}")
    columns[1].metric("Monitored roads", f"{runtime['segment_id'].nunique():,}")
    columns[2].metric(
        "Latest observation",
        str(timestamps.max()) if not timestamps.empty else "Unavailable",
    )
    columns[3].metric("Duplicate road/timestamps", f"{duplicate_count:,}")
    st.write({
        "Valid traffic records": int(traffic_valid.sum()),
        "Valid weather records": int(weather_valid.sum()),
    })
    st.dataframe(
        runtime.isna().sum().rename("Missing values").to_frame(),
        use_container_width=True,
    )
    if not valid_ratios.empty:
        st.write("Current speed-ratio distribution (valid traffic rows)")
        st.dataframe(valid_ratios.describe().to_frame("speed_ratio").T,
                     use_container_width=True)

    interval_rows = []
    for road, group in runtime.dropna(subset=["_timestamp"]).groupby("segment_id"):
        intervals = (
            group.sort_values("_timestamp")["_timestamp"]
            .drop_duplicates()
            .diff()
            .dt.total_seconds()
            .div(60)
            .dropna()
        )
        if not intervals.empty:
            interval_rows.append({
                "Road": road,
                "Intervals": len(intervals),
                "Median interval (min)": intervals.median(),
                "Minimum (min)": intervals.min(),
                "Maximum (min)": intervals.max(),
            })
    st.markdown("### Observation interval distribution")
    st.dataframe(pd.DataFrame(interval_rows), hide_index=True, use_container_width=True)

    st.markdown("### Runtime feature ranges vs synthetic training")
    feature_specs = [
        (
            "Short-term",
            "multi_dataset",
            {
                "current_speed_ratio": "current_speed_ratio",
                "current_speed": "current_speed",
                "free_flow_speed": "free_flow_speed",
                "hour_sin": "hour_sin",
                "hour_cos": "hour_cos",
                "day_of_week_sin": "day_of_week_sin",
                "day_of_week_cos": "day_of_week_cos",
                "is_weekend": "is_weekend",
                "temperature": "temperature",
                "humidity": "humidity",
                "precipitation": "precipitation",
                "wind_speed": "wind_speed",
            },
            traffic_valid & weather_valid,
        ),
        (
            "Date-based",
            "date_dataset",
            {
                "free_flow_speed": "free_flow_speed",
                "hour_sin": "hour_sin",
                "hour_cos": "hour_cos",
                "day_of_week_sin": "day_of_week_sin",
                "day_of_week_cos": "day_of_week_cos",
                "is_weekend": "is_weekend",
                "temperature": "temperature",
                "humidity": "humidity",
                "precipitation": "precipitation",
                "wind_speed": "wind_speed",
            },
            weather_valid,
        ),
        (
            "Congestion duration",
            "duration_dataset",
            {
                "current_speed_ratio": "current_speed_ratio",
                "current_speed": "current_speed",
                "free_flow_speed": "free_flow_speed",
                "hour_sin": "hour_sin",
                "hour_cos": "hour_cos",
                "day_of_week_sin": "day_of_week_sin",
                "day_of_week_cos": "day_of_week_cos",
                "is_weekend": "is_weekend",
                "temperature": "temperature",
                "humidity": "humidity",
                "precipitation": "precipitation",
                "wind_speed": "wind_speed",
            },
            traffic_valid & weather_valid,
        ),
    ]
    for label, dataset_key, mapping, valid_rows in feature_specs:
        training, training_error = csv_data(dataset_key)
        if training is None:
            show_load_error(f"{label} training features unavailable", training_error)
            continue
        st.write(f"#### {label}")
        comparison = range_comparison(
            training, runtime, mapping, valid_rows
        )
        training_roads = (
            set(training["segment_id"].dropna().astype(str))
            if "segment_id" in training else set()
        )
        runtime_roads = set(runtime["segment_id"].dropna().astype(str))
        unknown_roads = sorted(runtime_roads - training_roads)
        st.caption(
            f"Runtime road IDs not seen in training: {len(unknown_roads)}"
            + (f" ({', '.join(unknown_roads)})" if unknown_roads else "")
        )
        if comparison.empty:
            st.info("No compatible, valid input features are available for comparison.")
        else:
            st.dataframe(comparison, hide_index=True, use_container_width=True)
            outside = comparison[comparison["Outside count"] > 0]
            if not outside.empty:
                st.warning(
                    f"{len(outside)} compatible input feature(s) include values "
                    "outside the synthetic training range."
                )

    st.markdown("### Is there enough real history for an active duration episode?")
    statuses = []
    for road, group in runtime.sort_values("_timestamp").groupby("segment_id"):
        group = group.dropna(subset=["_timestamp", "current_speed_ratio"])
        if group.empty:
            continue
        latest = group.iloc[-1]
        if latest["current_speed_ratio"] >= 0.85:
            status = "Latest ratio is at/above recovery threshold"
        else:
            active = group[group["_timestamp"] > group.loc[
                group["current_speed_ratio"] >= 0.85, "_timestamp"
            ].max()] if (group["current_speed_ratio"] >= 0.85).any() else group
            entry = active[active["current_speed_ratio"] <= 0.80]
            if entry.empty:
                status = "No observed congestion start; history insufficient"
            else:
                episode_rows = active.loc[entry.index[0]:]
                gaps = episode_rows["_timestamp"].diff().dt.total_seconds().div(60)
                if (gaps.dropna() > 20).any():
                    status = "Observation gap >20 minutes; history insufficient"
                elif not traffic_valid.loc[episode_rows.index].all():
                    status = "Traffic record unavailable within candidate history"
                elif not weather_valid.loc[latest.name]:
                    status = "Latest weather record unavailable"
                else:
                    status = "Active episode context reconstructible from recorded history"
        statuses.append({
            "Road": road,
            "Latest timestamp": latest["_timestamp"],
            "Latest speed ratio": latest["current_speed_ratio"],
            "History assessment": status,
        })
    st.dataframe(pd.DataFrame(statuses), hide_index=True, use_container_width=True)
    st.caption(
        "No congestion episode is inferred from incomplete history. The thresholds "
        "shown are the existing experiment definitions (entry ≤0.80, recovery ≥0.85)."
    )


def render_methodology():
    st.header("Model testing methodology")
    st.dataframe(pd.DataFrame([
        {
            "Model": "Short-term multi-horizon",
            "Target": "Speed ratio at 15–180 minutes",
            "Data/split": "Synthetic; chronological 80/20 with 180-minute purge",
            "Baseline": "Persistence",
        },
        {
            "Model": "Date-based",
            "Target": "Speed ratio at selected date/hour",
            "Data/split": "Synthetic; chronological 80/20",
            "Baseline": "Typical-day",
        },
        {
            "Model": "Congestion duration",
            "Target": "Remaining minutes in a complete congestion episode",
            "Data/split": "Synthetic; chronological episode-level split",
            "Baseline": "Global median and road-duration",
        },
    ]), hide_index=True, use_container_width=True)
    st.markdown(
        "- MAE and RMSE are in speed-ratio units for speed models and minutes for duration.\n"
        "- Speed-ratio errors are ratios; multiply by 100 to express percentage points.\n"
        "- R² is unavailable for fewer than two observations or a constant target.\n"
        "- Subgroup tables include sample counts; small groups should not be over-interpreted.\n"
        "- The duration inference audit replays held-out episodes and is not independent evaluation.\n"
        "- Real TomTom/Open-Meteo observations are runtime inputs, not an established accuracy test set."
    )


st.set_page_config(
    page_title="Internal Model Lab | Bandung Traffic",
    page_icon="🧪",
    layout="wide",
)

st.title("Internal Model Testing Lab")
st.caption(
    "Read-only diagnostics for model behavior, prediction errors, test conditions, "
    "and runtime-input compatibility."
)
if st.button("Refresh data and clear cached files"):
    st.cache_data.clear()
    st.rerun()

tabs = st.tabs([
    "Experiment overview",
    "Short-term diagnostics",
    "Date-based diagnostics",
    "Congestion duration",
    "Real-world inputs",
    "Methodology",
])
with tabs[0]:
    render_overview()
with tabs[1]:
    render_multi_diagnostics()
with tabs[2]:
    render_date_diagnostics()
with tabs[3]:
    render_duration_diagnostics()
with tabs[4]:
    render_real_input_diagnostics()
with tabs[5]:
    render_methodology()
