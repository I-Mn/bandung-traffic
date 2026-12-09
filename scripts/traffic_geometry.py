"""TomTom road geometry persistence and dashboard map data helpers."""

import json
import math
import os
import tempfile
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
GEOMETRY_FILE = BASE_DIR / "data" / "monitoring_road_geometry.geojson"

RED = [180, 35, 24, 230]
AMBER = [217, 119, 6, 230]
GREEN = [24, 121, 78, 230]
GRAY = [120, 132, 148, 220]


def _coordinate_value(value, name):
    if isinstance(value, bool):
        raise ValueError(f"TomTom geometry {name} must be a finite number.")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"TomTom geometry {name} must be a finite number."
        ) from error
    if not math.isfinite(numeric):
        raise ValueError(f"TomTom geometry {name} must be a finite number.")
    return numeric


def tomtom_coordinates_to_path(flow_segment_data):
    """Return TomTom coordinates as GeoJSON/PyDeck [longitude, latitude] pairs."""
    if not isinstance(flow_segment_data, dict):
        raise ValueError("TomTom flowSegmentData must be an object.")

    coordinates = flow_segment_data.get("coordinates")
    if coordinates is None:
        return None
    if not isinstance(coordinates, dict):
        raise ValueError("TomTom coordinates must be an object.")

    points = coordinates.get("coordinate")
    if points is None:
        return None
    if not isinstance(points, list):
        raise ValueError("TomTom coordinates.coordinate must be a list.")
    if not points:
        return None
    if len(points) < 2:
        raise ValueError("TomTom road geometry must contain at least two points.")

    path = []
    for index, point in enumerate(points):
        if not isinstance(point, dict):
            raise ValueError(
                f"TomTom coordinate {index} must be an object."
            )
        if "latitude" not in point or "longitude" not in point:
            raise ValueError(
                f"TomTom coordinate {index} is missing latitude or longitude."
            )

        latitude = _coordinate_value(point["latitude"], "latitude")
        longitude = _coordinate_value(point["longitude"], "longitude")
        if not -90 <= latitude <= 90:
            raise ValueError(
                f"TomTom coordinate {index} latitude is outside [-90, 90]."
            )
        if not -180 <= longitude <= 180:
            raise ValueError(
                f"TomTom coordinate {index} longitude is outside [-180, 180]."
            )
        path.append([longitude, latitude])

    if len({(longitude, latitude) for longitude, latitude in path}) < 2:
        raise ValueError("TomTom road geometry must contain two distinct points.")
    return path


def _read_collection(path):
    geometry_path = Path(path)
    if not geometry_path.exists():
        return {"type": "FeatureCollection", "features": []}

    try:
        with geometry_path.open("r", encoding="utf-8") as file:
            collection = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Could not read road geometry file {geometry_path}: {error}"
        ) from error

    if (
        not isinstance(collection, dict)
        or collection.get("type") != "FeatureCollection"
        or not isinstance(collection.get("features"), list)
    ):
        raise ValueError(
            f"Road geometry file {geometry_path} must be a GeoJSON FeatureCollection."
        )
    return collection


def load_road_geometries(path=GEOMETRY_FILE):
    """Load stored LineStrings keyed by the monitoring segment ID."""
    collection = _read_collection(path)
    geometries = {}

    for index, feature in enumerate(collection["features"]):
        if not isinstance(feature, dict):
            raise ValueError(f"Road geometry feature {index} must be an object.")
        properties = feature.get("properties")
        geometry = feature.get("geometry")
        segment_id = (
            properties.get("segment_id")
            if isinstance(properties, dict)
            else None
        )
        if not isinstance(segment_id, str) or not segment_id.strip():
            raise ValueError(
                f"Road geometry feature {index} is missing properties.segment_id."
            )
        if segment_id in geometries:
            raise ValueError(f"Duplicate road geometry for {segment_id!r}.")
        if not isinstance(geometry, dict) or geometry.get("type") != "LineString":
            raise ValueError(
                f"Road geometry for {segment_id!r} must be a LineString."
            )

        raw_path = geometry.get("coordinates")
        if not isinstance(raw_path, list) or len(raw_path) < 2:
            raise ValueError(
                f"Road geometry for {segment_id!r} needs at least two coordinates."
            )
        normalized_path = []
        for coordinate in raw_path:
            if not isinstance(coordinate, list) or len(coordinate) < 2:
                raise ValueError(
                    f"Road geometry for {segment_id!r} has a malformed position."
                )
            longitude = _coordinate_value(coordinate[0], "longitude")
            latitude = _coordinate_value(coordinate[1], "latitude")
            if not -180 <= longitude <= 180 or not -90 <= latitude <= 90:
                raise ValueError(
                    f"Road geometry for {segment_id!r} has an out-of-range position."
                )
            normalized_path.append([longitude, latitude])
        geometries[segment_id] = normalized_path

    return geometries


def save_missing_road_geometry(
    segment_id,
    segment_name,
    flow_segment_data,
    observed_at=None,
    path=GEOMETRY_FILE,
):
    """Store TomTom geometry only if this monitoring ID has no saved path yet."""
    collection = _read_collection(path)
    existing_ids = {
        feature.get("properties", {}).get("segment_id")
        for feature in collection["features"]
        if isinstance(feature, dict)
        and isinstance(feature.get("properties"), dict)
    }
    if segment_id in existing_ids:
        return False

    coordinates = tomtom_coordinates_to_path(flow_segment_data)
    if coordinates is None:
        return None
    features = collection["features"]

    features.append({
        "type": "Feature",
        "properties": {
            "segment_id": str(segment_id),
            "segment_name": str(segment_name),
            "source": "TomTom Flow Segment Data",
            "observed_at": str(observed_at) if observed_at is not None else None,
        },
        "geometry": {
            "type": "LineString",
            "coordinates": coordinates,
        },
    })

    geometry_path = Path(path)
    geometry_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="\n",
            dir=geometry_path.parent,
            prefix=f".{geometry_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
            json.dump(collection, file, ensure_ascii=False, indent=2)
            file.write("\n")
        os.replace(temporary_path, geometry_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return True


def traffic_map_state(observation):
    """Return localized status and color for one current traffic observation."""
    freshness = observation.get("traffic_freshness")
    ratio = observation.get("speed_ratio")

    try:
        ratio = float(ratio)
    except (TypeError, ValueError):
        ratio = None
    if ratio is not None and not math.isfinite(ratio):
        ratio = None

    if freshness != "fresh" or ratio is None:
        label = "Data lama" if freshness == "stale" else "Tidak tersedia"
        return label, GRAY
    if ratio < 0.60:
        return "Macet berat", RED
    if ratio < 0.85:
        return "Padat", AMBER
    return "Lancar", GREEN


def _display_speed(value):
    if value is None:
        return "Tidak tersedia"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "Tidak tersedia"
    if not math.isfinite(numeric):
        return "Tidak tersedia"
    return f"{numeric:.0f} km/jam"


def build_traffic_map_records(
    roads,
    observations,
    geometries,
    timestamp_formatter=None,
):
    """Join road paths with current observations by stable segment ID."""
    records = []
    for road in roads:
        segment_id = str(road["segment_id"])
        observation = observations.get(segment_id, {})
        latitude = _coordinate_value(road.get("latitude"), "latitude")
        longitude = _coordinate_value(road.get("longitude"), "longitude")
        if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
            raise ValueError(
                f"Monitoring point for {segment_id!r} is out of range."
            )

        status, color = traffic_map_state(observation)
        last_success = observation.get("last_success_at")
        if timestamp_formatter is not None:
            last_observation = timestamp_formatter(last_success)
        elif last_success is None:
            last_observation = "Belum tersedia"
        else:
            last_observation = str(last_success)

        speed = observation.get("speed")
        free_flow = observation.get("free_flow")
        ratio = observation.get("speed_ratio")
        records.append({
            "segment_id": segment_id,
            "segment_name": str(road["segment_name"]),
            "path": geometries.get(segment_id),
            "point": [longitude, latitude],
            "color": color,
            "traffic_status": status,
            "current_speed_display": _display_speed(speed),
            "free_flow_speed_display": _display_speed(free_flow),
            "speed_ratio_display": (
                f"{float(ratio):.0%}"
                if ratio is not None and math.isfinite(float(ratio))
                else "Tidak tersedia"
            ),
            "last_observation": last_observation,
        })
    return records
