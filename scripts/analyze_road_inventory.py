"""Run offline quality analysis and static visualizations for the road inventory."""

from __future__ import annotations

import json
import math
import numbers
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import shapely
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

BASE_DIR = Path(__file__).resolve().parent.parent
INVENTORY_DIR = BASE_DIR / "data" / "road_inventory"
ANALYSIS_DIR = INVENTORY_DIR / "analysis"
METRIC_CRS = "EPSG:32748"
OSM_ATTRIBUTE_FIELDS = (
    "osmid",
    "name",
    "highway",
    "ref",
    "oneway",
    "lanes",
    "maxspeed",
    "surface",
    "access",
)
MAJOR_HIGHWAY_TAGS = {
    "motorway",
    "motorway_link",
    "trunk",
    "trunk_link",
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
}
PARALLEL_MIN_DISTANCE_M = 3.0
PARALLEL_MAX_DISTANCE_M = 30.0
PARALLEL_MAX_ANGLE_DEGREES = 15.0


class AnalysisError(RuntimeError):
    """Raised when the existing inventory cannot be analyzed consistently."""


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return len(value) == 0
    if isinstance(value, str):
        text = value.strip()
        if not text or text.casefold() in {"null", "none", "nan", "[]"}:
            return True
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                return False
            return isinstance(parsed, list) and len(parsed) == 0
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def parse_osm_ids(value: Any) -> list[str]:
    """Normalize scalar or JSON-serialized OSM way IDs to strings."""
    if _is_missing(value):
        return []
    if isinstance(value, (list, tuple, set, np.ndarray)):
        ids = []
        for item in value:
            ids.extend(parse_osm_ids(item))
        return ids
    if isinstance(value, numbers.Integral):
        return [str(int(value))]
    if isinstance(value, numbers.Real) and float(value).is_integer():
        return [str(int(value))]
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as error:
                raise ValueError(f"Malformed serialized OSM way IDs: {value!r}") from error
            if not isinstance(parsed, list):
                raise ValueError(f"Expected a list of OSM way IDs, got {value!r}.")
            return parse_osm_ids(parsed)
        return [text]
    return [str(value)]


def _parse_string_list(value: Any) -> list[str]:
    if _is_missing(value):
        return []
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [str(item).strip() for item in value if not _is_missing(item)]
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as error:
                raise ValueError(f"Malformed serialized OSM value: {value!r}") from error
            if not isinstance(parsed, list):
                raise ValueError(f"Expected a JSON list, got {value!r}.")
            return _parse_string_list(parsed)
        return [text]
    return [str(value)]


def normalize_highway_class(value: Any) -> str:
    values = sorted(set(_parse_string_list(value)))
    return ";".join(values) if values else "unknown"


def display_osm_values(value: Any) -> str | None:
    values = _parse_string_list(value)
    return "; ".join(values) if values else None


def highway_tags(value: Any) -> set[str]:
    tags = set()
    for item in _parse_string_list(value):
        tags.update(part.strip() for part in item.split(";") if part.strip())
    return tags


def normalized_geometry_keys(geometries: gpd.GeoSeries) -> pd.Series:
    normalized = shapely.normalize(geometries.array)
    keys = shapely.to_wkb(normalized, hex=True)
    return pd.Series(keys, index=geometries.index, dtype="string")


def summarize_classification(roads: gpd.GeoDataFrame) -> pd.DataFrame:
    frame = roads.copy()
    frame["highway_class"] = frame["highway"].map(normalize_highway_class)
    total_length = float(frame["length_m"].sum())
    rows = []
    for highway_class, group in frame.groupby("highway_class", sort=True):
        way_ids = set()
        osm_values = group["original_osmid"] if "original_osmid" in group else group["osmid"]
        for value in osm_values:
            way_ids.update(parse_osm_ids(value))
        directed_length = float(group["length_m"].sum())
        rows.append(
            {
                "highway_class": highway_class,
                "segment_count": int(len(group)),
                "directed_length_m": directed_length,
                "directed_length_km": directed_length / 1000,
                "share_of_total_directed_length_pct": (
                    directed_length / total_length * 100 if total_length else 0.0
                ),
                "unique_osm_way_id_count": int(len(way_ids)),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["directed_length_m", "highway_class"],
        ascending=[False, True],
        ignore_index=True,
    )


def missing_attribute_summary(roads: gpd.GeoDataFrame) -> dict[str, dict[str, Any]]:
    result = {}
    for field in OSM_ATTRIBUTE_FIELDS:
        if field not in roads.columns:
            missing_count = len(roads)
        else:
            missing_count = int(roads[field].map(_is_missing).sum())
        result[field] = {
            "missing_count": missing_count,
            "present_count": int(len(roads) - missing_count),
            "missing_share_pct": (
                missing_count / len(roads) * 100 if len(roads) else 0.0
            ),
        }
    return result


def _bearing_degrees(geometry: Any) -> float:
    if geometry.geom_type == "MultiLineString":
        geometry = max(geometry.geoms, key=lambda part: part.length)
    start = geometry.interpolate(0.25, normalized=True)
    end = geometry.interpolate(0.75, normalized=True)
    dx = end.x - start.x
    dy = end.y - start.y
    return math.degrees(math.atan2(dy, dx)) % 180


def estimate_parallel_candidates(
    roads_metric: gpd.GeoDataFrame,
    chunk_size: int = 2000,
) -> dict[str, Any]:
    major_mask = roads_metric["highway"].map(
        lambda value: bool(highway_tags(value) & MAJOR_HIGHWAY_TAGS)
    )
    candidates = roads_metric.loc[major_mask].drop_duplicates(
        "_geometry_key"
    ).reset_index(drop=True)
    candidates = candidates.loc[
        candidates.geometry.geom_type.isin(("LineString", "MultiLineString"))
        & (candidates.geometry.length >= 25)
    ].reset_index(drop=True)
    if candidates.empty:
        return {
            "candidate_pair_count": 0,
            "unique_candidate_segment_count": 0,
            "maximum_search_distance_m": PARALLEL_MAX_DISTANCE_M,
            "minimum_centerline_distance_m": PARALLEL_MIN_DISTANCE_M,
            "maximum_orientation_difference_degrees": PARALLEL_MAX_ANGLE_DEGREES,
            "sample_pairs": [],
        }

    spatial_index = candidates.sindex
    geometries = candidates.geometry.array
    bearings = np.array([_bearing_degrees(geometry) for geometry in geometries])
    physical_ids = candidates["physical_segment_id"].fillna("").astype(str).to_numpy()
    way_ids = [
        set(parse_osm_ids(value))
        for value in (
            candidates["original_osmid"]
            if "original_osmid" in candidates
            else candidates["osmid"]
        )
    ]
    count = 0
    examples = []

    for start in range(0, len(candidates), chunk_size):
        stop = min(start + chunk_size, len(candidates))
        candidate_indices = spatial_index.query(
            geometries[start:stop],
            predicate="dwithin",
            distance=PARALLEL_MAX_DISTANCE_M,
        )
        left = start + candidate_indices[0]
        right = candidate_indices[1]
        unique_order = left < right
        left = left[unique_order]
        right = right[unique_order]
        if len(left) == 0:
            continue

        distances = shapely.distance(geometries.take(left), geometries.take(right))
        angle_differences = np.abs(bearings[left] - bearings[right])
        angle_differences = np.minimum(angle_differences, 180 - angle_differences)
        eligible = (
            (distances >= PARALLEL_MIN_DISTANCE_M)
            & (angle_differences <= PARALLEL_MAX_ANGLE_DEGREES)
            & (physical_ids[left] != physical_ids[right])
        )
        for left_index, right_index, distance, angle, keep in zip(
            left,
            right,
            distances,
            angle_differences,
            eligible,
        ):
            if not keep or not way_ids[left_index].isdisjoint(way_ids[right_index]):
                continue
            count += 1
            if len(examples) < 20:
                left_row = candidates.iloc[int(left_index)]
                right_row = candidates.iloc[int(right_index)]
                examples.append(
                    {
                        "segment_id_a": str(left_row["segment_id"]),
                        "segment_id_b": str(right_row["segment_id"]),
                        "centerline_distance_m": float(distance),
                        "orientation_difference_degrees": float(angle),
                        "highway_class_a": normalize_highway_class(left_row["highway"]),
                        "highway_class_b": normalize_highway_class(right_row["highway"]),
                        "name_a": display_osm_values(left_row.get("name")),
                        "name_b": display_osm_values(right_row.get("name")),
                    }
                )

    return {
        "candidate_pair_count": count,
        "unique_candidate_segment_count": int(len(candidates)),
        "maximum_search_distance_m": PARALLEL_MAX_DISTANCE_M,
        "minimum_centerline_distance_m": PARALLEL_MIN_DISTANCE_M,
        "maximum_orientation_difference_degrees": PARALLEL_MAX_ANGLE_DEGREES,
        "sample_pairs": examples,
    }


def audit_direction_and_physical_roads(
    roads: gpd.GeoDataFrame,
    roads_metric: gpd.GeoDataFrame,
) -> dict[str, Any]:
    geometry_keys = roads["_geometry_key"]
    edge_identity = pd.DataFrame(
        {
            "segment_id": roads["segment_id"].astype(str),
            "physical_segment_id": roads["physical_segment_id"].fillna("").astype(str),
            "u": roads["u"].astype(str),
            "v": roads["v"].astype(str),
            "geometry_key": geometry_keys.astype(str),
        }
    )
    reverse_lookup = edge_identity[
        edge_identity["physical_segment_id"] != ""
    ]
    left = reverse_lookup.rename(
        columns={"segment_id": "segment_id_a", "u": "u_a", "v": "v_a"}
    )
    right = reverse_lookup.rename(
        columns={"segment_id": "segment_id_b", "u": "u_b", "v": "v_b"}
    )
    pairs = left.merge(
        right,
        left_on=["physical_segment_id", "geometry_key", "u_a", "v_a"],
        right_on=["physical_segment_id", "geometry_key", "v_b", "u_b"],
        how="inner",
    )
    pairs = pairs.loc[pairs["segment_id_a"] < pairs["segment_id_b"]].drop_duplicates(
        ["segment_id_a", "segment_id_b"]
    )

    geometry_counts = geometry_keys.value_counts()
    duplicate_groups = geometry_counts[geometry_counts > 1]
    unique_geometry_roads = roads.drop_duplicates("_geometry_key")
    directed_length = float(roads["length_m"].sum())
    geometry_deduplicated_length = float(unique_geometry_roads["length_m"].sum())
    way_column = "original_osmid" if "original_osmid" in roads else "osmid"
    way_ids = set()
    for value in roads[way_column]:
        way_ids.update(parse_osm_ids(value))

    parallel = estimate_parallel_candidates(roads_metric)
    return {
        "inventory_segment_count": int(len(roads)),
        "source_directed_edge_count": int(roads["original_edge_id"].nunique()),
        "directed_length_m": directed_length,
        "unique_osm_way_id_count": int(len(way_ids)),
        "unique_physical_segment_id_count": int(
            roads["physical_segment_id"].nunique(dropna=True)
        ),
        "exact_normalized_geometry_group_count": int(geometry_keys.nunique()),
        "exact_duplicate_geometry_group_count": int(len(duplicate_groups)),
        "exact_duplicate_geometry_excess_segment_count": int(
            (duplicate_groups - 1).sum()
        ),
        "potential_reverse_direction_pair_count": int(len(pairs)),
        "directed_segments_in_potential_reverse_pairs": int(
            pairs[["segment_id_a", "segment_id_b"]].stack().nunique()
        ),
        "geometry_deduplicated_length_m": geometry_deduplicated_length,
        "geometry_deduplicated_length_km": geometry_deduplicated_length / 1000,
        "directed_to_geometry_deduplicated_length_ratio": (
            directed_length / geometry_deduplicated_length
            if geometry_deduplicated_length
            else None
        ),
        "parallel_carriageway_candidates": parallel,
        "methodology": {
            "reverse_pairs": (
                "Pairs require reversed original u/v endpoints, the same "
                "physical_segment_id, and an exact normalized geometry match. "
                "These are potential reverse-direction pairs, not proof of traffic "
                "direction or independent physical carriageways."
            ),
            "geometry_deduplication": (
                "The estimate sums one directed length per exact normalized geometry "
                "key. It is a geometric deduplication estimate, not a count of "
                "confirmed physical roads; overlapping distinct roads can be merged "
                "and geometrically different reverse records can remain separate."
            ),
            "parallel_carriageways": (
                "Candidates are unique geometries tagged motorway, trunk, primary, "
                "or secondary (including links), at least 25 m long, 3-30 m apart, "
                "with orientation difference at most 15 degrees and disjoint OSM way "
                "IDs. Candidates may be frontage roads, ramps, or nearby streets; "
                "the heuristic is not an authoritative carriageway classifier."
            ),
        },
    }


def calculate_administrative_distribution(
    roads: gpd.GeoDataFrame,
    boundaries: gpd.GeoDataFrame,
    metric_crs: str = METRIC_CRS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if boundaries["region_key"].duplicated().any():
        raise AnalysisError("Administrative boundary region_key values must be unique.")

    roads_metric = roads.to_crs(metric_crs).reset_index(drop=True)
    regions_metric = boundaries.to_crs(metric_crs).reset_index(drop=True)
    regions_metric["region_area_km2"] = regions_metric.geometry.area / 1_000_000
    roads_for_join = roads_metric[
        ["segment_id", "highway_class", "geometry"]
    ].copy()
    regions_for_join = regions_metric[
        ["region_key", "region_name", "region_area_km2", "geometry"]
    ].copy()
    pairs = gpd.sjoin(
        roads_for_join,
        regions_for_join,
        how="inner",
        predicate="intersects",
    )
    region_geometries = regions_metric.geometry.to_numpy()[
        pairs["index_right"].to_numpy(dtype=int)
    ]
    intersections = shapely.intersection(pairs.geometry.array, region_geometries)
    pairs["attributed_length_m"] = shapely.length(intersections)
    pairs = pairs.loc[pairs["attributed_length_m"] > 0]

    by_region = pairs.groupby(
        ["region_key", "region_name", "region_area_km2"],
        sort=False,
        as_index=False,
    ).agg(
        segment_count=("segment_id", "nunique"),
        directed_length_m=("attributed_length_m", "sum"),
    )
    by_class = pairs.groupby(
        ["region_key", "region_name", "highway_class"],
        sort=False,
        as_index=False,
    ).agg(
        segment_count=("segment_id", "nunique"),
        directed_length_m=("attributed_length_m", "sum"),
    )
    totals_lookup = by_region.set_index("region_key").to_dict("index")
    class_lookup = {
        key: group
        for key, group in by_class.groupby("region_key", sort=False)
    }

    rows = []
    for _, region in regions_metric.iterrows():
        region_key = region["region_key"]
        region_name = region["region_name"]
        area_km2 = float(region["region_area_km2"])
        total = totals_lookup.get(
            region_key,
            {"segment_count": 0, "directed_length_m": 0.0},
        )
        total_length = float(total["directed_length_m"])

        def append_row(
            row_type: str,
            highway_class: str,
            segment_count: int,
            length_m: float,
        ) -> None:
            rows.append(
                {
                    "row_type": row_type,
                    "region_key": region_key,
                    "region_name": region_name,
                    "highway_class": highway_class,
                    "region_area_km2": area_km2,
                    "segment_count": int(segment_count),
                    "directed_length_m": float(length_m),
                    "directed_length_km": float(length_m) / 1000,
                    "share_of_region_directed_length_pct": (
                        float(length_m) / total_length * 100 if total_length else 0.0
                    ),
                    "directed_road_km_per_km2": (
                        float(length_m) / 1000 / area_km2 if area_km2 else 0.0
                    ),
                }
            )

        append_row(
            "total",
            "ALL",
            int(total["segment_count"]),
            total_length,
        )
        for _, class_row in class_lookup.get(region_key, pd.DataFrame()).iterrows():
            append_row(
                "highway_class",
                str(class_row["highway_class"]),
                int(class_row["segment_count"]),
                float(class_row["directed_length_m"]),
            )

    table = pd.DataFrame(rows)
    regional_length = float(
        table.loc[table["row_type"] == "total", "directed_length_m"].sum()
    )
    return table, {
        "region_count": int(boundaries["region_key"].nunique()),
        "region_keys": sorted(boundaries["region_key"].astype(str).tolist()),
        "region_segment_counts": {
            str(row["region_key"]): int(row["segment_count"])
            for _, row in table.loc[table["row_type"] == "total"].iterrows()
        },
        "aggregate_region_directed_length_m": regional_length,
        "regional_length_reconciliation_difference_m": regional_length
        - float(roads["length_m"].sum()),
        "length_attribution_method": (
            "Each clipped road line is spatially joined to intersecting administrative "
            "polygons in EPSG:32748, intersected with each polygon, and only the "
            "in-polygon line length is attributed. Segment counts are distinct "
            "segment IDs with positive in-region length; a cross-boundary segment can "
            "count in more than one region."
        ),
    }


def _map_group(value: Any) -> str:
    tags = highway_tags(value)
    for candidate in ("motorway", "trunk", "primary", "secondary", "tertiary"):
        if candidate in tags or f"{candidate}_link" in tags:
            return candidate
    return "local/other"


def _save_overview_map(
    roads_metric: gpd.GeoDataFrame,
    boundaries_metric: gpd.GeoDataFrame,
    study_area_metric: Any,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(11, 9))
    gpd.GeoSeries([study_area_metric], crs=METRIC_CRS).plot(
        ax=ax,
        color="#f4f6f8",
        edgecolor="#243447",
        linewidth=1.2,
        zorder=0,
    )
    roads_metric.plot(
        ax=ax,
        color="#586575",
        linewidth=0.18,
        alpha=0.48,
        rasterized=True,
        zorder=1,
    )
    boundaries_metric.boundary.plot(
        ax=ax,
        color="#c44536",
        linewidth=0.55,
        alpha=0.85,
        zorder=2,
    )
    ax.set_title("Cekungan Bandung OSM road inventory", fontsize=15, pad=12)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _save_classification_map(
    roads_metric: gpd.GeoDataFrame,
    boundaries_metric: gpd.GeoDataFrame,
    study_area_metric: Any,
    output_path: Path,
) -> None:
    colors = {
        "local/other": "#c8cdd3",
        "tertiary": "#8f72b4",
        "secondary": "#3288bd",
        "primary": "#f0a202",
        "trunk": "#d1495b",
        "motorway": "#5b2a86",
    }
    widths = {
        "local/other": 0.12,
        "tertiary": 0.18,
        "secondary": 0.30,
        "primary": 0.42,
        "trunk": 0.50,
        "motorway": 0.58,
    }
    fig, ax = plt.subplots(figsize=(11, 9))
    gpd.GeoSeries([study_area_metric], crs=METRIC_CRS).plot(
        ax=ax,
        color="#fbfbfa",
        edgecolor="#263238",
        linewidth=1.0,
        zorder=0,
    )
    for group in ("local/other", "tertiary", "secondary", "primary", "trunk", "motorway"):
        subset = roads_metric.loc[roads_metric["_map_group"] == group]
        if not subset.empty:
            subset.plot(
                ax=ax,
                color=colors[group],
                linewidth=widths[group],
                alpha=0.78,
                rasterized=True,
                zorder=1,
            )
    boundaries_metric.boundary.plot(
        ax=ax,
        color="#37474f",
        linewidth=0.4,
        alpha=0.65,
        zorder=2,
    )
    legend = [
        Line2D([0], [0], color=colors[group], lw=2.2, label=group)
        for group in ("motorway", "trunk", "primary", "secondary", "tertiary", "local/other")
    ]
    ax.legend(handles=legend, loc="lower left", frameon=True, title="OSM highway group")
    ax.set_title("Road network by OSM highway class", fontsize=15, pad=12)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _save_administrative_map(
    boundaries_metric: gpd.GeoDataFrame,
    administrative_summary: pd.DataFrame,
    output_path: Path,
) -> None:
    totals = administrative_summary.loc[
        administrative_summary["row_type"] == "total"
    ]
    plotted = boundaries_metric.merge(
        totals[
            [
                "region_key",
                "directed_length_km",
                "directed_road_km_per_km2",
                "segment_count",
            ]
        ],
        on="region_key",
        how="left",
        validate="one_to_one",
    )
    fig, (bar_ax, map_ax) = plt.subplots(1, 2, figsize=(15, 8))
    bar_data = totals.sort_values("directed_length_km")
    bar_ax.barh(
        bar_data["region_name"],
        bar_data["directed_length_km"],
        color="#367c8b",
    )
    bar_ax.set_xlabel("Directed road length inside region (km)")
    bar_ax.set_title("Regional road length")
    bar_ax.grid(axis="x", alpha=0.25)
    plotted.plot(
        ax=map_ax,
        column="directed_road_km_per_km2",
        cmap="YlOrRd",
        edgecolor="#39434d",
        linewidth=0.7,
        legend=True,
        legend_kwds={"label": "Directed road km per km²", "shrink": 0.72},
        missing_kwds={"color": "#eeeeee"},
    )
    for _, region in plotted.iterrows():
        point = region.geometry.representative_point()
        map_ax.annotate(
            str(region["region_name"]).replace("Kecamatan ", ""),
            (point.x, point.y),
            ha="center",
            va="center",
            fontsize=6.5,
            color="#1f2933",
        )
    map_ax.set_title("Directed road-length density")
    map_ax.set_axis_off()
    fig.suptitle("Road distribution across the nine administrative areas", fontsize=15)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def analyze_inventory(
    inventory_dir: Path = INVENTORY_DIR,
    output_dir: Path = ANALYSIS_DIR,
) -> dict[str, Any]:
    inventory_dir = inventory_dir.resolve()
    output_dir = output_dir.resolve()
    if output_dir == inventory_dir:
        raise AnalysisError("Analysis output must not overwrite the source inventory.")
    if output_dir != (inventory_dir / "analysis").resolve():
        raise AnalysisError(
            "Analysis output must be the inventory's separate analysis subdirectory."
        )

    required_inputs = (
        "road_segments.csv",
        "road_segments.geojson",
        "cekungan_bandung_roads_source.graphml",
        "road_inventory_summary.json",
        "boundary_geometry_audit.csv",
        "admin_boundaries.geojson",
        "study_area.geojson",
    )
    missing_inputs = [
        name for name in required_inputs if not (inventory_dir / name).is_file()
    ]
    if missing_inputs:
        raise AnalysisError("Missing required inventory inputs: " + ", ".join(missing_inputs))

    output_dir.mkdir(parents=True, exist_ok=True)
    source_summary = json.loads(
        (inventory_dir / "road_inventory_summary.json").read_text(encoding="utf-8")
    )
    roads = gpd.read_file(inventory_dir / "road_segments.geojson")
    road_geojson_columns = list(roads.columns)
    boundaries = gpd.read_file(inventory_dir / "admin_boundaries.geojson")
    study_area_frame = gpd.read_file(inventory_dir / "study_area.geojson")
    audit = pd.read_csv(
        inventory_dir / "boundary_geometry_audit.csv",
        usecols=["original_edge_id", "classification"],
        low_memory=False,
    )
    csv_path = inventory_dir / "road_segments.csv"
    csv_columns = list(pd.read_csv(csv_path, nrows=0).columns)
    csv_inventory = pd.read_csv(
        csv_path,
        usecols=["segment_id", "length_m"],
        dtype={"segment_id": "string"},
        low_memory=False,
    )
    if len(study_area_frame) != 1:
        raise AnalysisError("Expected exactly one study-area geometry.")
    if roads.crs is None or boundaries.crs is None:
        raise AnalysisError("Road and boundary layers must have a declared CRS.")
    if not {"segment_id", "original_edge_id", "physical_segment_id", "u", "v", "osmid", "highway", "length_m", "geometry"}.issubset(roads.columns):
        raise AnalysisError("Road GeoJSON is missing required analysis fields.")
    if not {"region_key", "region_name", "geometry"}.issubset(boundaries.columns):
        raise AnalysisError("Administrative GeoJSON is missing required region fields.")

    roads["length_m"] = pd.to_numeric(roads["length_m"], errors="raise")
    csv_inventory["length_m"] = pd.to_numeric(csv_inventory["length_m"], errors="raise")
    road_ids = roads["segment_id"].astype(str)
    csv_ids = csv_inventory["segment_id"].astype(str)
    csv_geojson_ids_match = (
        len(csv_inventory) == len(roads)
        and not road_ids.duplicated().any()
        and not csv_ids.duplicated().any()
        and set(road_ids) == set(csv_ids)
    )
    csv_geojson_length_delta_m = float(
        csv_inventory["length_m"].sum() - roads["length_m"].sum()
    )
    if not csv_geojson_ids_match:
        raise AnalysisError("CSV and GeoJSON segment identities or counts do not match.")

    roads["highway_class"] = roads["highway"].map(normalize_highway_class)
    roads["_geometry_key"] = normalized_geometry_keys(roads.geometry)
    roads["_map_group"] = roads["highway"].map(_map_group)
    roads_metric = roads.to_crs(METRIC_CRS)
    roads_metric["_geometry_key"] = roads["_geometry_key"].to_numpy()
    roads_metric["highway_class"] = roads["highway_class"].to_numpy()
    roads_metric["_map_group"] = roads["_map_group"].to_numpy()
    geometry_valid_count = int(
        (
            roads.geometry.is_valid
            & ~roads.geometry.is_empty
            & roads.geometry.geom_type.isin(("LineString", "MultiLineString"))
            & (roads_metric.geometry.length > 0)
        ).sum()
    )

    directed_segment_count = int(len(roads))
    directed_length_m = float(roads["length_m"].sum())
    class_summary = summarize_classification(roads)
    missing_attributes = missing_attribute_summary(roads)
    unnamed_count = int(roads["name"].map(_is_missing).sum())
    all_way_ids = set()
    way_field = "original_osmid" if "original_osmid" in roads else "osmid"
    for value in roads[way_field]:
        all_way_ids.update(parse_osm_ids(value))

    administrative_summary, administrative_metrics = calculate_administrative_distribution(
        roads,
        boundaries,
    )
    direction_audit = audit_direction_and_physical_roads(roads, roads_metric)
    direction_audit["source_directed_edge_count"] = int(
        source_summary["network"]["directed_edge_count"]
    )
    direction_audit["source_edges_with_clipped_components_count"] = int(
        roads["original_edge_id"].nunique()
    )
    direction_audit["fully_external_source_edge_count"] = int(
        source_summary["clipping"]["fully_external_edge_count_excluded"]
    )
    study_area_metric = gpd.GeoSeries(
        [study_area_frame.geometry.iloc[0]],
        crs=study_area_frame.crs,
    ).to_crs(METRIC_CRS).iloc[0]
    boundaries_metric = boundaries.to_crs(METRIC_CRS)

    class_path = output_dir / "road_classification_summary.csv"
    admin_path = output_dir / "administrative_road_summary.csv"
    direction_path = output_dir / "road_direction_audit.json"
    overview_path = output_dir / "road_network_overview.png"
    class_map_path = output_dir / "road_classification_map.png"
    admin_plot_path = output_dir / "administrative_road_distribution.png"
    report_path = output_dir / "inventory_quality_report.json"

    class_summary.to_csv(class_path, index=False)
    administrative_summary.to_csv(admin_path, index=False)
    direction_path.write_text(
        json.dumps(direction_audit, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    _save_overview_map(roads_metric, boundaries_metric, study_area_metric, overview_path)
    _save_classification_map(
        roads_metric,
        boundaries_metric,
        study_area_metric,
        class_map_path,
    )
    _save_administrative_map(
        boundaries_metric,
        administrative_summary,
        admin_plot_path,
    )

    audit_original_edges = int(audit["original_edge_id"].nunique())
    admin_length_delta = float(
        administrative_metrics["regional_length_reconciliation_difference_m"]
    )
    class_count_reconciles = int(class_summary["segment_count"].sum()) == directed_segment_count
    class_length_delta = float(class_summary["directed_length_m"].sum() - directed_length_m)
    all_nine_regions = (
        boundaries["region_key"].nunique() == 9
        and administrative_summary.loc[
            administrative_summary["row_type"] == "total",
            "region_key",
        ].nunique()
        == 9
    )
    validation_errors = []
    checks = {
        "all_nine_administrative_regions_represented": bool(all_nine_regions),
        "csv_geojson_segment_ids_match": bool(csv_geojson_ids_match),
        "csv_geojson_directed_lengths_reconcile": abs(csv_geojson_length_delta_m) <= 0.1,
        "classification_segment_counts_reconcile": bool(class_count_reconciles),
        "classification_directed_lengths_reconcile": abs(class_length_delta) <= 0.1,
        "administrative_lengths_reconcile_with_inventory": (
            abs(admin_length_delta) <= max(1.0, directed_length_m * 0.001)
        ),
        "all_road_geometries_are_valid_lines": geometry_valid_count == directed_segment_count,
        "boundary_audit_matches_source_edge_count": (
            audit_original_edges == int(source_summary["network"]["directed_edge_count"])
        ),
    }
    for name, passed in checks.items():
        if not passed:
            validation_errors.append(name)

    report = {
        "analysis_mode": "offline; no external API or network calls",
        "inventory_files": {
            "road_segments_csv": "road_segments.csv",
            "road_segments_geojson": "road_segments.geojson",
            "source_graphml": "cekungan_bandung_roads_source.graphml",
            "boundary_geometry_audit": "boundary_geometry_audit.csv",
            "administrative_boundaries": "admin_boundaries.geojson",
            "study_area": "study_area.geojson",
        },
        "input_schemas": {
            "road_segments_csv_columns": csv_columns,
            "road_segments_geojson_columns": road_geojson_columns,
            "administrative_boundary_columns": list(boundaries.columns),
            "boundary_audit_columns": list(
                pd.read_csv(
                    inventory_dir / "boundary_geometry_audit.csv",
                    nrows=0,
                ).columns
            ),
            "road_geometry_crs": roads.crs.to_string(),
            "administrative_boundary_crs": boundaries.crs.to_string(),
            "metric_analysis_crs": METRIC_CRS,
        },
        "inventory": {
            "clipped_directed_segment_count": directed_segment_count,
            "source_directed_edge_count": int(source_summary["network"]["directed_edge_count"]),
            "directed_length_m": directed_length_m,
            "directed_length_km": directed_length_m / 1000,
            "unique_osm_way_id_count": int(len(all_way_ids)),
            "source_graph_unique_osm_way_id_count": int(
                source_summary["network"]["unique_osm_way_count"]
            ),
            "unnamed_segment_count": unnamed_count,
            "unnamed_segment_share_pct": (
                unnamed_count / directed_segment_count * 100
                if directed_segment_count
                else 0.0
            ),
            "unique_estimated_physical_segment_id_count": int(
                roads["physical_segment_id"].nunique(dropna=True)
            ),
        },
        "road_classification": {
            "classification_count": int(len(class_summary)),
            "segment_count_sum": int(class_summary["segment_count"].sum()),
            "directed_length_m_sum": float(class_summary["directed_length_m"].sum()),
            "share_pct_sum": float(
                class_summary["share_of_total_directed_length_pct"].sum()
            ),
            "classification_basis": (
                "Each serialized highway tag list is normalized to a sorted "
                "semicolon-joined label. This retains combined OSM tags as a distinct "
                "class combination so counts and directed lengths reconcile exactly."
            ),
        },
        "missing_osm_attributes": missing_attributes,
        "administrative_distribution": administrative_metrics,
        "direction_and_physical_road_audit": direction_audit,
        "boundary_geometry_audit": {
            "source_edge_rows": int(len(audit)),
            "unique_original_directed_edge_ids": audit_original_edges,
            "classification_counts": {
                str(key): int(value)
                for key, value in audit["classification"].value_counts().items()
            },
        },
        "methodology_and_limitations": [
            "Administrative road lengths use exact line/polygon intersections in EPSG:32748; midpoint assignment is not used.",
            "Regional segment counts are counts of distinct clipped segment IDs with positive length in that region. A segment crossing a regional boundary can count in multiple regions.",
            "The nine regions are analyzed independently. Any shared boundary line can contribute to both regions, so their summed lengths can differ slightly from the inventory total.",
            "OSM highway tags stored as lists are kept as normalized tag combinations for classification reconciliation.",
            "Unique OSM way IDs are not unique physical roads. One way can contain many graph edges, and parallel carriageways can be distinct ways.",
            "physical_segment_id is an estimate inherited from the inventory generator and is not ground truth.",
            "Exact geometry deduplication and reverse-pair detection can miss near-identical lines or flag genuinely overlapping separate roads.",
            "Parallel carriageway results are proximity/orientation candidates, not confirmed physical-road pairs.",
            "Road classifications and attributes reflect the OSM snapshot used to create the inventory; missing tags are reported, not imputed.",
            "Visualization layers are rendered to static PNGs; the source GeoJSON is not simplified or modified.",
        ],
        "validation": {
            "passed": all(checks.values()),
            "checks": checks,
            "errors": validation_errors,
        },
        "analysis_outputs": [
            class_path.name,
            admin_path.name,
            direction_path.name,
            overview_path.name,
            class_map_path.name,
            admin_plot_path.name,
        ],
    }
    (output_dir / "inventory_quality_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    reopened_class = pd.read_csv(class_path)
    reopened_admin = pd.read_csv(admin_path)
    reopened_direction = json.loads(direction_path.read_text(encoding="utf-8"))
    reopened_images = [
        plt.imread(path)
        for path in (overview_path, class_map_path, admin_plot_path)
    ]
    report_reopens = json.loads(report_path.read_text(encoding="utf-8"))
    output_checks = {
        "classification_csv_reopens": not reopened_class.empty,
        "administrative_csv_reopens": len(reopened_admin) >= 9,
        "direction_json_reopens": bool(reopened_direction),
        "all_pngs_reopen": all(image.ndim in (2, 3) for image in reopened_images),
        "quality_report_json_reopens": bool(report_reopens),
    }
    report["validation"]["checks"].update(output_checks)
    report["validation"]["passed"] = (
        report["validation"]["passed"] and all(output_checks.values())
    )
    report["validation"]["errors"] = [
        name for name, passed in report["validation"]["checks"].items() if not passed
    ]
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    if not report["validation"]["passed"]:
        raise AnalysisError(
            "Inventory analysis validation failed: "
            + ", ".join(report["validation"]["errors"])
        )
    return report


def main() -> int:
    report = analyze_inventory()
    inventory = report["inventory"]
    administrative = report["administrative_distribution"]
    print("Offline road inventory analysis complete.")
    print("Directed segments:", inventory["clipped_directed_segment_count"])
    print("Directed length (km):", round(inventory["directed_length_km"], 3))
    print("Unique OSM way IDs:", inventory["unique_osm_way_id_count"])
    print("Administrative regions:", administrative["region_count"])
    print("Validation:", report["validation"]["passed"])
    print("Output:", ANALYSIS_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
