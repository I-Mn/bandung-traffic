"""Build an OpenStreetMap road inventory for the Bandung Basin study area."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import networkx as nx
import osmnx as ox
import pandas as pd
import requests
from osmnx import _http as ox_http
from osmnx import _overpass as ox_overpass
from shapely.geometry import Point, shape
from shapely.prepared import prep
from shapely.ops import unary_union


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = BASE_DIR / "data" / "road_inventory"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
BIG_SERVICE_URL = (
    "https://geoservices.big.go.id/rbi/rest/services/"
    "BATASWILAYAH/BATAS_KECAMATAN_AR/MapServer"
)
BIG_LAYER_URL = f"{BIG_SERVICE_URL}/0"
BIG_QUERY_URL = f"{BIG_LAYER_URL}/query"
NETWORK_TYPE = "drive_service"
ADMIN_LEVEL = {"regency_or_city": "5", "district": "6"}
PARENT_BOUNDARY_TOLERANCE_METERS = 100
METRIC_CRS = "EPSG:32748"
CLIP_TOLERANCE_METERS = 0.01
MIN_CLIPPED_LENGTH_METERS = 0.01
REPORTED_VALIDATION_BUFFER_METERS = 100
IMPORTANT_OSM_FIELDS = (
    "osmid",
    "original_osmid",
    "name",
    "highway",
    "ref",
    "oneway",
    "lanes",
    "maxspeed",
    "surface",
    "access",
)


@dataclass(frozen=True)
class Region:
    key: str
    name: str
    query: str
    level: str
    parent: str
    aliases: tuple[str, ...]


MAIN_REGIONS = (
    Region(
        "kota_bandung", "Kota Bandung",
        "Kota Bandung, Jawa Barat, Indonesia",
        ADMIN_LEVEL["regency_or_city"], "West Java",
        ("Kota Bandung", "Bandung"),
    ),
    Region(
        "kota_cimahi", "Kota Cimahi",
        "Kota Cimahi, Jawa Barat, Indonesia",
        ADMIN_LEVEL["regency_or_city"], "West Java",
        ("Kota Cimahi", "Cimahi"),
    ),
    Region(
        "kabupaten_bandung", "Kabupaten Bandung",
        "Kabupaten Bandung, Jawa Barat, Indonesia",
        ADMIN_LEVEL["regency_or_city"], "West Java",
        ("Kabupaten Bandung", "Bandung Regency"),
    ),
    Region(
        "kabupaten_bandung_barat", "Kabupaten Bandung Barat",
        "Kabupaten Bandung Barat, Jawa Barat, Indonesia",
        ADMIN_LEVEL["regency_or_city"], "West Java",
        (
            "Kabupaten Bandung Barat",
            "Bandung Barat",
            "Bandung Barat Regency",
            "West Bandung Regency",
        ),
    ),
)

SUMEDANG_PARENT = Region(
    "kabupaten_sumedang",
    "Kabupaten Sumedang (parent validation only)",
    "Kabupaten Sumedang, Jawa Barat, Indonesia",
    ADMIN_LEVEL["regency_or_city"],
    "West Java",
    ("Kabupaten Sumedang", "Sumedang Regency", "Sumedang"),
)

DISTRICT_REGIONS = (
    Region(
        "jatinangor", "Kecamatan Jatinangor",
        "Kecamatan Jatinangor, Kabupaten Sumedang, Jawa Barat, Indonesia",
        ADMIN_LEVEL["district"], "Sumedang",
        ("Jatinangor", "Kecamatan Jatinangor"),
    ),
    Region(
        "cimanggung", "Kecamatan Cimanggung",
        "Kecamatan Cimanggung, Kabupaten Sumedang, Jawa Barat, Indonesia",
        ADMIN_LEVEL["district"], "Sumedang",
        ("Cimanggung", "Kecamatan Cimanggung"),
    ),
    Region(
        "sukasari_sumedang", "Kecamatan Sukasari (Kabupaten Sumedang)",
        "Kecamatan Sukasari, Kabupaten Sumedang, Jawa Barat, Indonesia",
        ADMIN_LEVEL["district"], "Sumedang",
        ("Sukasari", "Kecamatan Sukasari"),
    ),
    Region(
        "tanjungsari", "Kecamatan Tanjungsari",
        "Kecamatan Tanjungsari, Kabupaten Sumedang, Jawa Barat, Indonesia",
        ADMIN_LEVEL["district"], "Sumedang",
        ("Tanjungsari", "Kecamatan Tanjungsari"),
    ),
    Region(
        "pamulihan", "Kecamatan Pamulihan",
        "Kecamatan Pamulihan, Kabupaten Sumedang, Jawa Barat, Indonesia",
        ADMIN_LEVEL["district"], "Sumedang",
        ("Pamulihan", "Kecamatan Pamulihan"),
    ),
)

REGIONS = MAIN_REGIONS + DISTRICT_REGIONS

OUTPUT_FILES = (
    "admin_boundaries.geojson",
    "study_area.geojson",
    "road_segments.csv",
    "road_segments.geojson",
    "cekungan_bandung_roads_source.graphml",
    "boundary_geometry_audit.csv",
    "road_inventory_summary.json",
    "road_inventory.log",
)


class InventoryError(RuntimeError):
    """Raised when a required inventory stage cannot be completed safely."""


def normalize_text(value: Any) -> str:
    return " ".join(str(value).strip().casefold().split())


def name_matches(value: Any, aliases: tuple[str, ...]) -> bool:
    normalized = normalize_text(value)
    return any(normalized == normalize_text(alias) for alias in aliases)


def make_session() -> requests.Session:
    session = requests.Session()
    contact = os.getenv("BANDUNG_OSM_CONTACT")
    user_agent = "BandungRoadInventory/1.0 (OpenStreetMap research inventory)"
    if contact:
        user_agent += f"; contact: {contact}"
    session.headers.update({"User-Agent": user_agent})
    return session


def cached_nominatim_search(
    region: Region,
    session: requests.Session,
    cache_dir: Path,
    force_refresh: bool,
    previous_request: list[float],
) -> list[dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"nominatim_{region.key}.json"
    if cache_file.exists() and not force_refresh:
        with cache_file.open(encoding="utf-8") as file:
            return json.load(file)

    wait = 1.1 - (time.monotonic() - previous_request[0])
    if wait > 0:
        time.sleep(wait)

    params = {
        "q": region.query,
        "format": "jsonv2",
        "limit": 10,
        "addressdetails": 1,
        "extratags": 1,
        "polygon_geojson": 1,
    }
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            response = session.get(NOMINATIM_URL, params=params, timeout=60)
            previous_request[0] = time.monotonic()
            if response.status_code == 429 or response.status_code >= 500:
                retry_after = response.headers.get("Retry-After")
                delay = int(retry_after) if retry_after and retry_after.isdigit() else 2 ** (attempt + 1)
                time.sleep(delay)
                response.raise_for_status()
            response.raise_for_status()
            results = response.json()
            if not isinstance(results, list):
                raise InventoryError(f"Unexpected Nominatim response for {region.name}.")
            cache_file.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
            return results
        except (requests.RequestException, ValueError) as error:
            last_error = error
            if attempt < 2:
                time.sleep(2 ** (attempt + 1))

    raise InventoryError(
        f"Nominatim lookup failed for {region.name}: {last_error}"
    )


def request_json(
    session: requests.Session,
    url: str,
    params: dict[str, Any],
    logger: logging.Logger,
) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            response = session.get(url, params=params, timeout=60)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise InventoryError(f"Unexpected JSON response from {url}.")
            if "error" in payload:
                raise InventoryError(
                    f"GIS service returned an error for {url}: {payload['error']}"
                )
            return payload
        except requests.RequestException as error:
            last_error = error
            if attempt < 2:
                delay = 2 ** (attempt + 1)
                logger.warning(
                    "GIS request failed (attempt %d/3): %s; retrying in %d s.",
                    attempt + 1,
                    error,
                    delay,
                )
                time.sleep(delay)
        except ValueError as error:
            last_error = error
            if attempt < 2:
                time.sleep(2 ** (attempt + 1))

    raise InventoryError(f"GIS request failed after 3 attempts for {url}: {last_error}")


def fetch_official_district_boundaries(
    session: requests.Session,
    cache_dir: Path,
    force_refresh: bool,
    logger: logging.Logger,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    service_cache = cache_dir / "big_kecamatan_service.json"
    data_cache = cache_dir / "big_kecamatan.geojson"

    if not force_refresh and service_cache.exists() and data_cache.exists():
        with service_cache.open(encoding="utf-8") as file:
            service_metadata = json.load(file)
        with data_cache.open(encoding="utf-8") as file:
            feature_collection = json.load(file)
    else:
        logger.info("Reading administrative layer metadata from BIG.")
        service = request_json(session, BIG_SERVICE_URL, {"f": "json"}, logger)
        layer = request_json(session, BIG_LAYER_URL, {"f": "json"}, logger)
        if "Badan Informasi Geospasial" not in service.get("copyrightText", ""):
            raise InventoryError(
                "The configured kecamatan boundary service did not identify "
                "Badan Informasi Geospasial as its publisher."
            )
        if layer.get("name") != "Area Batas Wilayah Administrasi Kecamatan":
            raise InventoryError(
                "The configured BIG layer is not the expected kecamatan polygon layer."
            )
        if layer.get("geometryType") != "esriGeometryPolygon":
            raise InventoryError("The BIG kecamatan layer is not polygon geometry.")

        fields = {field.get("name") for field in layer.get("fields", [])}
        required_fields = {
            "OBJECTID", "WADMKC", "WADMKK", "WADMPR", "TIPADM", "KDCPUM"
        }
        missing_fields = required_fields - fields
        if missing_fields:
            raise InventoryError(
                "The BIG layer is missing required validation fields: "
                + ", ".join(sorted(missing_fields))
            )

        names = ",".join(
            "'" + region.aliases[0].replace("'", "''") + "'"
            for region in DISTRICT_REGIONS
        )
        where = (
            f"WADMKC IN ({names}) "
            "AND WADMKK = 'Sumedang' "
            "AND WADMPR = 'Jawa Barat'"
        )
        logger.info(
            "Retrieving the five requested Sumedang kecamatan from the BIG polygon layer."
        )
        feature_collection = request_json(
            session,
            BIG_QUERY_URL,
            {
                "where": where,
                "outFields": (
                    "OBJECTID,NAMOBJ,WADMKC,WADMKK,WADMPR,TIPADM,"
                    "KDCPUM,LUASWH,UUPP"
                ),
                "returnGeometry": "true",
                "outSR": "4326",
                "f": "geojson",
            },
            logger,
        )
        service_metadata = {
            "publisher": service.get("copyrightText"),
            "service_description": service.get("serviceDescription"),
            "service_url": BIG_SERVICE_URL,
            "layer_id": layer.get("id"),
            "layer_name": layer.get("name"),
            "layer_url": BIG_LAYER_URL,
            "query_url": BIG_QUERY_URL,
        }

    if feature_collection.get("type") != "FeatureCollection":
        raise InventoryError("BIG did not return a GeoJSON FeatureCollection.")
    if "Badan Informasi Geospasial" not in (service_metadata.get("publisher") or ""):
        raise InventoryError(
            "Cached official boundary metadata does not identify BIG as the publisher."
        )
    if service_metadata.get("layer_name") != "Area Batas Wilayah Administrasi Kecamatan":
        raise InventoryError("Cached BIG metadata does not identify the expected layer.")

    features = feature_collection.get("features")
    if not isinstance(features, list):
        raise InventoryError("BIG GeoJSON response does not contain a feature list.")
    selected = []
    errors = []
    for region in DISTRICT_REGIONS:
        matches = []
        for feature in features:
            properties = feature.get("properties", {})
            if not name_matches(properties.get("WADMKC", ""), region.aliases):
                continue
            if normalize_text(properties.get("WADMKK", "")) != "sumedang":
                continue
            if normalize_text(properties.get("WADMPR", "")) != "jawa barat":
                continue
            try:
                administrative_type = int(properties.get("TIPADM", -1))
            except (TypeError, ValueError):
                continue
            if administrative_type != 3:
                continue
            geometry_data = feature.get("geometry")
            if not geometry_data:
                continue
            geometry = shape(geometry_data)
            if (
                geometry.is_empty
                or geometry.geom_type not in ("Polygon", "MultiPolygon")
                or not geometry.is_valid
            ):
                continue
            matches.append((feature, properties, geometry))

        if len(matches) != 1:
            errors.append(
                f"{region.name}: expected one BIG polygon with parent Sumedang "
                f"and province Jawa Barat; found {len(matches)}."
            )
        else:
            selected.append((region, *matches[0]))

    if errors:
        raise InventoryError("BIG district boundary validation failed: " + " ".join(errors))

    rows = []
    for region, feature, properties, geometry in selected:
        rows.append({
            "region_key": region.key,
            "region_name": region.name,
            "query": (
                f"BIG layer filter: WADMKC={properties['WADMKC']}; "
                f"WADMKK={properties['WADMKK']}; WADMPR={properties['WADMPR']}"
            ),
            "osm_type": None,
            "osm_id": None,
            "name": properties.get("NAMOBJ") or properties.get("WADMKC"),
            "admin_level": None,
            "parent_region": properties["WADMKK"],
            "display_name": (
                f"{properties.get('NAMOBJ') or properties['WADMKC']}, "
                f"{properties['WADMKK']}, {properties['WADMPR']}"
            ),
            "address_json": json.dumps(properties, ensure_ascii=False, default=str),
            "boundary_source": "Badan Informasi Geospasial (BIG)",
            "boundary_id": properties.get("KDCPUM") or feature.get("id"),
            "administrative_level": "Kecamatan (TIPADM=3)",
            "geometry": geometry,
        })

    service_metadata["record_count"] = len(rows)
    service_metadata["administrative_level_code"] = 3
    if not force_refresh:
        service_cache.write_text(
            json.dumps(service_metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        data_cache.write_text(
            json.dumps(feature_collection, ensure_ascii=False),
            encoding="utf-8",
        )
    logger.info(
        "Validated %d BIG kecamatan polygons; parent=Sumedang, province=Jawa Barat.",
        len(rows),
    )
    return rows, service_metadata


def candidate_boundary_results(
    region: Region,
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    candidates = []
    for result in results:
        osm_type = result.get("osm_type")
        if osm_type not in ("relation", "way"):
            continue
        if result.get("category") != "boundary" or result.get("type") != "administrative":
            continue
        if not name_matches(result.get("name", ""), region.aliases):
            continue
        geometry_data = result.get("geojson")
        if not geometry_data:
            continue
        geometry = shape(geometry_data)
        if geometry.geom_type not in ("Polygon", "MultiPolygon") or geometry.is_empty:
            continue
        candidate = dict(result)
        candidate["_geometry"] = geometry
        candidates.append(candidate)
    return candidates


def parent_matches(region: Region, address: dict[str, Any]) -> bool:
    values = [normalize_text(value) for value in address.values()]
    if region.parent == "West Java":
        return any(value in ("jawa barat", "west java") for value in values)
    return any("sumedang" in value for value in values)


def fetch_and_validate_boundaries(
    output_dir: Path,
    force_refresh: bool,
    logger: logging.Logger,
) -> tuple[gpd.GeoDataFrame, Any, dict[str, Any]]:
    session = make_session()
    cache_dir = output_dir / ".cache" / "boundaries"
    previous_request = [0.0]
    searched_regions = MAIN_REGIONS + (SUMEDANG_PARENT,)
    results_by_region = {}

    for region in searched_regions:
        logger.info("Looking up administrative boundary: %s", region.query)
        results = cached_nominatim_search(
            region, session, cache_dir, force_refresh, previous_request
        )
        matches = candidate_boundary_results(region, results)
        if not matches:
            raise InventoryError(
                f"No unambiguous administrative polygon candidates matched "
                f"{region.name!r}. Search results must match its exact name and "
                "administrative boundary type."
            )
        results_by_region[region.key] = matches

    selected_by_key = {}
    selection_errors = []
    for region in searched_regions:
        valid = []
        for candidate in results_by_region[region.key]:
            tags = candidate.get("extratags", {})
            if str(tags.get("admin_level", "")) != region.level:
                continue
            address = candidate.get("address", {})
            if not parent_matches(region, address):
                continue
            valid.append((
                candidate,
                {
                    "name": candidate.get("name"),
                    "admin_level": tags["admin_level"],
                    "boundary": "administrative",
                },
            ))

        if len(valid) != 1:
            selection_errors.append(
                f"{region.name}: expected exactly one matching boundary "
                f"(level {region.level}, parent {region.parent}); found {len(valid)}."
            )
        else:
            selected_by_key[region.key] = valid[0]

    if selection_errors:
        raise InventoryError("Boundary validation failed: " + " ".join(selection_errors))

    sumedang_candidate, _sumedang_tags = selected_by_key[SUMEDANG_PARENT.key]
    sumedang_geometry = sumedang_candidate["_geometry"]
    district_rows, big_source_metadata = fetch_official_district_boundaries(
        session,
        output_dir / ".cache" / "big",
        force_refresh,
        logger,
    )
    sumedang_projected = gpd.GeoSeries(
        [sumedang_geometry],
        crs="EPSG:4326",
    ).to_crs("EPSG:32748").iloc[0]
    parent_tolerance = sumedang_projected.buffer(
        PARENT_BOUNDARY_TOLERANCE_METERS
    )
    for row in district_rows:
        metric_geometry = gpd.GeoSeries(
            [row["geometry"]],
            crs="EPSG:4326",
        ).to_crs("EPSG:32748").iloc[0]
        if not parent_tolerance.covers(metric_geometry):
            raise InventoryError(
                f"Official BIG boundary {row['region_name']} extends more than "
                f"{PARENT_BOUNDARY_TOLERANCE_METERS} m beyond the verified OSM "
                "Kabupaten Sumedang boundary."
            )

    rows = []
    selected_main = [
        (region, *selected_by_key[region.key])
        for region in MAIN_REGIONS
    ]
    for region, candidate, tags in selected_main:
        geometry = candidate["_geometry"]
        rows.append({
            "region_key": region.key,
            "region_name": region.name,
            "query": region.query,
            "osm_type": candidate["osm_type"],
            "osm_id": int(candidate["osm_id"]),
            "name": tags.get("name"),
            "admin_level": str(tags.get("admin_level")),
            "parent_region": region.parent,
            "display_name": candidate.get("display_name", ""),
            "address_json": json.dumps(
                candidate.get("address", {}),
                ensure_ascii=False,
                default=str,
            ),
            "boundary_source": "OpenStreetMap via Nominatim",
            "boundary_id": f"{candidate['osm_type']}/{candidate['osm_id']}",
            "administrative_level": "Kabupaten/Kota",
            "geometry": geometry,
        })
    rows.extend(district_rows)

    boundaries = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
    if len(boundaries) != len(REGIONS):
        raise InventoryError(
            f"Expected {len(REGIONS)} validated boundaries; got {len(boundaries)}."
        )
    if not boundaries.geometry.is_valid.all():
        raise InventoryError("At least one administrative boundary geometry is invalid.")

    study_area = unary_union(boundaries.geometry.tolist())
    if study_area.is_empty or not study_area.is_valid:
        raise InventoryError("Merged study-area polygon is empty or invalid.")

    area_km2 = float(
        gpd.GeoSeries([study_area], crs="EPSG:4326").to_crs("EPSG:32748").area.iloc[0]
        / 1_000_000
    )
    region_metadata = [
        {
            "region": region.name,
            "source": "OpenStreetMap via Nominatim",
            "boundary_id": f"{candidate['osm_type']}/{candidate['osm_id']}",
            "admin_level": str(tags["admin_level"]),
            "administrative_level": "Kabupaten/Kota",
            "parent": region.parent,
            "display_name": candidate.get("display_name", ""),
        }
        for region, candidate, tags in selected_main
    ]
    region_metadata.extend(
        {
            "region": row["region_name"],
            "source": row["boundary_source"],
            "boundary_id": row["boundary_id"],
            "admin_level": None,
            "administrative_level": row["administrative_level"],
            "parent": row["parent_region"],
            "display_name": row["display_name"],
        }
        for row in district_rows
    )
    metadata = {
        "regions": region_metadata,
        "sources": [
            {
                "provider": "OpenStreetMap",
                "service": "Nominatim",
                "url": NOMINATIM_URL,
                "regions_used": [region.name for region in MAIN_REGIONS],
            },
            big_source_metadata,
        ],
    }
    logger.info(
        "Validated %d administrative boundaries; merged area %.2f km2.",
        len(boundaries),
        area_km2,
    )
    return boundaries, study_area, metadata


def print_boundary_preview(
    boundaries: gpd.GeoDataFrame,
    metadata: dict[str, Any],
    study_area: Any,
) -> None:
    area_km2 = float(
        gpd.GeoSeries([study_area], crs="EPSG:4326").to_crs("EPSG:32748").area.iloc[0]
        / 1_000_000
    )
    print("\nValidated administrative boundaries (before any road-network request):")
    for item in metadata["regions"]:
        print(
            f"- {item['region']}: {item['source']} / {item['boundary_id']}, "
            f"administrative_level={item['administrative_level']}, "
            f"admin_level={item['admin_level']}, parent={item['parent']}"
        )
        print(f"  {item['display_name']}")
    print("\nBoundary data sources:")
    for source in metadata["sources"]:
        print(
            f"- {source.get('publisher', source.get('provider'))}: "
            f"{source.get('service_description', source.get('service', ''))}"
        )
    print(
        f"Study area: {len(boundaries)} regions, {area_km2:.2f} km2, "
        f"valid={study_area.is_valid}"
    )


def write_boundary_files(
    boundaries: gpd.GeoDataFrame,
    study_area: Any,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    boundaries.to_file(
        output_dir / "admin_boundaries.geojson",
        driver="GeoJSON",
        index=False,
    )
    gpd.GeoDataFrame(
        [{"name": "Kawasan Perkotaan Cekungan Bandung", "region_count": len(REGIONS)}],
        geometry=[study_area],
        crs="EPSG:4326",
    ).to_file(
        output_dir / "study_area.geojson",
        driver="GeoJSON",
        index=False,
    )


def validate_boundary_exports(
    output_dir: Path,
    logger: logging.Logger,
) -> None:
    boundaries = gpd.read_file(output_dir / "admin_boundaries.geojson")
    study_area = gpd.read_file(output_dir / "study_area.geojson")
    expected_keys = {region.key for region in REGIONS}
    if len(boundaries) != len(REGIONS):
        raise InventoryError(
            f"Expected {len(REGIONS)} exported boundaries; found {len(boundaries)}."
        )
    if set(boundaries["region_key"]) != expected_keys:
        raise InventoryError("Exported boundaries do not contain all nine required areas.")
    if boundaries["region_key"].duplicated().any():
        raise InventoryError("An exported administrative boundary is duplicated.")
    if not boundaries.geometry.is_valid.all():
        raise InventoryError("An exported administrative geometry is invalid.")
    if len(study_area) != 1 or not study_area.geometry.is_valid.all():
        raise InventoryError("The exported merged study-area geometry is invalid.")
    logger.info(
        "Reopened and validated %d administrative boundaries and the study-area polygon.",
        len(boundaries),
    )


def format_osm_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, (list, tuple, set)):
        return json.dumps(list(value), ensure_ascii=False, default=str)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return value


def osm_id_values(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value]
    return [str(value)]


def extract_road_segments(graph: nx.MultiDiGraph) -> gpd.GeoDataFrame:
    edges = ox.convert.graph_to_gdfs(
        graph,
        nodes=False,
        edges=True,
        fill_edge_geometry=True,
    )
    records = []
    for (u, v, key), edge in edges.iterrows():
        attrs = edge.to_dict()
        geometry = attrs.get("geometry")
        osmids = sorted(osm_id_values(attrs.get("osmid")))
        original_edge_id = f"{u}:{v}:{key}"
        physical_id = None
        if osmids:
            endpoints = sorted((str(u), str(v)))
            physical_key = "|".join((*endpoints, *osmids))
            physical_id = "physical_" + hashlib.sha256(
                physical_key.encode("utf-8")
            ).hexdigest()[:20]

        record = {
            "segment_id": original_edge_id,
            "original_edge_id": original_edge_id,
            "physical_segment_id": physical_id,
            "u": str(u),
            "v": str(v),
            "key": str(key),
            "osmid": attrs.get("osmid"),
            "original_osmid": attrs.get("osmid"),
            "name": attrs.get("name"),
            "highway": attrs.get("highway"),
            "ref": attrs.get("ref"),
            "oneway": attrs.get("oneway"),
            "lanes": attrs.get("lanes"),
            "maxspeed": attrs.get("maxspeed"),
            "surface": attrs.get("surface"),
            "access": attrs.get("access"),
            "length_m": float(attrs.get("length", 0.0)),
            "geometry": geometry,
        }
        records.append(record)

    segments = gpd.GeoDataFrame(
        records,
        geometry="geometry",
        crs=edges.crs,
    )
    return segments


def line_components(geometry: Any) -> list[Any]:
    if geometry is None or geometry.is_empty:
        return []
    if geometry.geom_type == "LineString":
        return [geometry]
    if geometry.geom_type in ("MultiLineString", "GeometryCollection"):
        return [
            line
            for component in geometry.geoms
            for line in line_components(component)
        ]
    return []


def clip_road_segments(
    segments: gpd.GeoDataFrame,
    study_area: Any,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame, dict[str, Any]]:
    metric_segments = segments.to_crs(METRIC_CRS)
    metric_area = gpd.GeoSeries(
        [study_area],
        crs=segments.crs,
    ).to_crs(METRIC_CRS).iloc[0]
    prepared_area = prep(metric_area)
    prepared_reported_tolerance_area = prep(
        metric_area.buffer(REPORTED_VALIDATION_BUFFER_METERS)
    )
    output_records = []
    audit_records = []

    for (_, row), (_, metric_row) in zip(
        segments.iterrows(),
        metric_segments.iterrows(),
    ):
        geometry = metric_row.geometry
        edge_id = str(row.get("original_edge_id", row["segment_id"]))
        geometry_type = geometry.geom_type if geometry is not None else "None"
        line_type = geometry_type in ("LineString", "MultiLineString")
        geometry_valid = bool(
            geometry is not None
            and not geometry.is_empty
            and geometry.is_valid
            and line_type
        )
        original_length = (
            float(geometry.length)
            if geometry is not None and not geometry.is_empty and line_type
            else 0.0
        )
        fully_covered = bool(geometry_valid and prepared_area.covers(geometry))
        intersects = bool(
            geometry_valid
            and (fully_covered or prepared_area.intersects(geometry))
        )
        inside_geometry = None
        if fully_covered:
            inside_geometry = geometry
        elif geometry_valid and intersects:
            inside_geometry = geometry.intersection(metric_area)
        inside_parts = line_components(inside_geometry)
        inside_length = (
            original_length
            if fully_covered
            else sum(part.length for part in inside_parts)
        )
        outside_length = (
            max(0.0, original_length - inside_length)
            if geometry_valid
            else 0.0
        )
        components = [
            part
            for part in inside_parts
            if part.length > MIN_CLIPPED_LENGTH_METERS and part.is_valid
        ]

        endpoints_inside = False
        endpoint_statuses: tuple[bool, bool] | None = None
        if geometry_valid:
            source_lines = line_components(geometry)
            if source_lines:
                first = metric_area.covers(Point(source_lines[0].coords[0]))
                last = metric_area.covers(Point(source_lines[-1].coords[-1]))
                endpoint_statuses = (bool(first), bool(last))
                endpoints_inside = bool(first and last)

        if not geometry_valid or original_length <= MIN_CLIPPED_LENGTH_METERS:
            category = "invalid_or_unexpected"
        elif inside_length <= MIN_CLIPPED_LENGTH_METERS:
            category = "fully_outside"
        elif outside_length <= CLIP_TOLERANCE_METERS:
            category = "fully_inside"
        elif endpoint_statuses is not None and endpoint_statuses[0] != endpoint_statuses[1]:
            category = "crossing_study_area_boundary"
        else:
            category = "partially_intersecting"

        audit_records.append(
            {
                "original_edge_id": edge_id,
                "u": row["u"],
                "v": row["v"],
                "key": row["key"],
                "osmid": format_osm_value(row.get("osmid")),
                "name": format_osm_value(row.get("name")),
                "highway": format_osm_value(row.get("highway")),
                "geometry_type": geometry_type,
                "geometry_valid": geometry_valid,
                "original_length_m": original_length,
                "inside_length_m": inside_length,
                "outside_length_m": outside_length,
                "outside_length_percent": (
                    outside_length / original_length * 100
                    if original_length > 0
                    else 0.0
                ),
                "both_endpoints_inside": endpoints_inside,
                "intersects_study_area": intersects,
                "exceeded_original_100m_validation_buffer": bool(
                    geometry_valid
                    and not prepared_reported_tolerance_area.covers(geometry)
                ),
                "classification": category,
                "clipped_part_count": len(components),
            }
        )

        for part_index, part in enumerate(components, start=1):
            output_record = row.to_dict()
            output_record["original_edge_id"] = edge_id
            output_record["original_osmid"] = row.get("osmid")
            output_record["clipped_part_id"] = part_index
            output_record["segment_id"] = f"{edge_id}|part-{part_index:03d}"
            output_record["original_length_m"] = original_length
            output_record["length_m"] = float(part.length)
            output_record["geometry"] = part
            output_records.append(output_record)

    clipped_metric = gpd.GeoDataFrame(
        output_records,
        geometry="geometry",
        crs=METRIC_CRS,
        columns=(
            list(segments.columns)
            + [
                column
                for column in (
                    "original_edge_id",
                    "original_osmid",
                    "clipped_part_id",
                    "original_length_m",
                )
                if column not in segments.columns
            ]
        ),
    )
    clipped = clipped_metric.to_crs(segments.crs)
    audit = pd.DataFrame(audit_records)

    classification_counts = audit["classification"].value_counts().to_dict()
    split_rows = audit[audit["clipped_part_count"] > 1]
    clipped_rows = audit[
        (audit["inside_length_m"] > MIN_CLIPPED_LENGTH_METERS)
        & (audit["outside_length_m"] > CLIP_TOLERANCE_METERS)
    ]
    stats = {
        "metric_crs": METRIC_CRS,
        "clip_tolerance_m": CLIP_TOLERANCE_METERS,
        "minimum_clipped_length_m": MIN_CLIPPED_LENGTH_METERS,
        "original_downloaded_edge_count": int(len(audit)),
        "fully_inside_edge_count": int(classification_counts.get("fully_inside", 0)),
        "boundary_crossing_edge_count": int(
            classification_counts.get("crossing_study_area_boundary", 0)
        ),
        "partially_intersecting_edge_count": int(
            classification_counts.get("partially_intersecting", 0)
        ),
        "fully_external_edge_count_excluded": int(
            classification_counts.get("fully_outside", 0)
        ),
        "invalid_geometry_edge_count": int(
            classification_counts.get("invalid_or_unexpected", 0)
        ),
        "edges_exceeding_original_100m_validation_buffer": int(
            audit["exceeded_original_100m_validation_buffer"].sum()
        ),
        "clipped_edge_count": int(len(clipped_rows)),
        "split_original_edge_count": int(len(split_rows)),
        "split_output_component_count": int(
            split_rows["clipped_part_count"].sum()
        ) if not split_rows.empty else 0,
        "original_total_road_length_m": round(
            float(audit["original_length_m"].sum()), 3
        ),
        "final_in_boundary_road_length_m": round(
            float(clipped["length_m"].sum()), 3
        ),
        "total_excluded_length_m": round(
            float(audit["outside_length_m"].sum()), 3
        ),
        "category_counts": {
            category: int(classification_counts.get(category, 0))
            for category in (
                "fully_inside",
                "crossing_study_area_boundary",
                "partially_intersecting",
                "fully_outside",
                "invalid_or_unexpected",
            )
        },
        "category_lengths_m": {
            category: round(
                float(
                    audit.loc[
                        audit["classification"] == category,
                        "original_length_m",
                    ].sum()
                ),
                3,
            )
            for category in (
                "fully_inside",
                "crossing_study_area_boundary",
                "partially_intersecting",
                "fully_outside",
                "invalid_or_unexpected",
            )
        },
        "category_inside_lengths_m": {
            category: round(
                float(
                    audit.loc[
                        audit["classification"] == category,
                        "inside_length_m",
                    ].sum()
                ),
                3,
            )
            for category in (
                "fully_inside",
                "crossing_study_area_boundary",
                "partially_intersecting",
                "fully_outside",
                "invalid_or_unexpected",
            )
        },
        "category_outside_lengths_m": {
            category: round(
                float(
                    audit.loc[
                        audit["classification"] == category,
                        "outside_length_m",
                    ].sum()
                ),
                3,
            )
            for category in (
                "fully_inside",
                "crossing_study_area_boundary",
                "partially_intersecting",
                "fully_outside",
                "invalid_or_unexpected",
            )
        },
        "classification_definitions": {
            "fully_inside": (
                "Any measurable outside line length is no greater than the documented "
                f"{CLIP_TOLERANCE_METERS} m clipping tolerance."
            ),
            "crossing_study_area_boundary": (
                "The line has measurable inside and outside length, and its two "
                "endpoints have different inside/outside status."
            ),
            "partially_intersecting": (
                "The line has measurable inside and outside length, but its two "
                "endpoints have the same inside/outside status or are not a single "
                "directed LineString endpoint pair."
            ),
            "fully_outside": (
                "No meaningful line length intersects the study area; point-only "
                "touches are excluded."
            ),
            "invalid_or_unexpected": (
                "The source geometry is empty, invalid, non-linear, or too short."
            ),
        },
        "validation_status": "pending",
    }
    return clipped, audit, stats


def assign_regions(
    segments: gpd.GeoDataFrame,
    boundaries: gpd.GeoDataFrame,
) -> tuple[list[str | None], dict[str, dict[str, float | int]]]:
    projected_segments = segments.to_crs("EPSG:32748")
    projected_boundaries = boundaries.to_crs("EPSG:32748")
    assignments: list[str | None] = []
    totals: dict[str, dict[str, float | int]] = {
        region: {"segment_count": 0, "road_length_km": 0.0}
        for region in boundaries["region_name"]
    }
    totals["Unassigned"] = {"segment_count": 0, "road_length_km": 0.0}

    for (_, segment), (_, metric_segment) in zip(
        segments.iterrows(),
        projected_segments.iterrows(),
    ):
        point = metric_segment.geometry.interpolate(0.5, normalized=True)
        matches = [
            row["region_name"]
            for _, row in projected_boundaries.iterrows()
            if row.geometry.covers(point)
        ]
        region_name = matches[0] if matches else None
        assignments.append(region_name)
        bucket = region_name or "Unassigned"
        totals[bucket]["segment_count"] += 1
        totals[bucket]["road_length_km"] += float(segment["length_m"]) / 1000

    for values in totals.values():
        values["road_length_km"] = round(float(values["road_length_km"]), 3)
    return assignments, totals


def classification_summary(segments: gpd.GeoDataFrame) -> dict[str, dict[str, Any]]:
    counts: dict[str, dict[str, Any]] = {}
    for _, row in segments.iterrows():
        value = row["highway"]
        if isinstance(value, (list, tuple, set)):
            label = ";".join(sorted(str(item) for item in value))
        elif value is None or (isinstance(value, float) and pd.isna(value)):
            label = "unknown"
        else:
            label = str(value)
        bucket = counts.setdefault(label, {"segment_count": 0, "road_length_km": 0.0})
        bucket["segment_count"] += 1
        bucket["road_length_km"] += float(row["length_m"]) / 1000
    for values in counts.values():
        values["road_length_km"] = round(values["road_length_km"], 3)
    return dict(sorted(counts.items()))


def unique_named_roads(segments: gpd.GeoDataFrame) -> set[str]:
    names = set()
    for value in segments["name"]:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            continue
        values = value if isinstance(value, (list, tuple, set)) else [value]
        names.update(str(name).strip() for name in values if str(name).strip())
    return names


def unique_osm_way_count(graph: nx.MultiDiGraph) -> int:
    ways = set()
    for _, _, _, attrs in graph.edges(keys=True, data=True):
        ways.update(osm_id_values(attrs.get("osmid")))
    return len(ways)


def build_summary(
    graph: nx.MultiDiGraph,
    segments: gpd.GeoDataFrame,
    boundaries: gpd.GeoDataFrame,
    boundary_metadata: dict[str, Any],
    clipping_stats: dict[str, Any],
) -> dict[str, Any]:
    assignments, by_region = assign_regions(segments, boundaries)
    segments["admin_region"] = assignments
    missing = {
        field: int(
            segments[field].apply(
                lambda value: value is None
                or (isinstance(value, float) and pd.isna(value))
            ).sum()
        )
        for field in IMPORTANT_OSM_FIELDS
    }
    physical_ids = segments["physical_segment_id"].dropna().unique()
    return {
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_source": (
            "Road network: OpenStreetMap via OSMnx/Overpass. Main administrative "
            "boundaries: OpenStreetMap via Nominatim. Sumedang kecamatan boundaries: "
            "Badan Informasi Geospasial (BIG) ArcGIS REST."
        ),
        "network_type": NETWORK_TYPE,
        "osmnx_version": ox.__version__,
        "crs": "EPSG:4326",
        "study_area": {
            "name": "Kawasan Perkotaan Cekungan Bandung",
            "administrative_regions": boundary_metadata["regions"],
            "boundary_sources": boundary_metadata["sources"],
            "output_geometry_tolerance_meters": CLIP_TOLERANCE_METERS,
            "district_parent_tolerance_meters": PARENT_BOUNDARY_TOLERANCE_METERS,
        },
        "network": {
            "node_count": int(graph.number_of_nodes()),
            "directed_edge_count": int(graph.number_of_edges()),
            "road_segment_count": int(len(segments)),
            "total_road_length_km": round(float(segments["length_m"].sum()) / 1000, 3),
            "unique_osm_way_count": unique_osm_way_count(graph),
            "unique_named_road_count": len(unique_named_roads(segments)),
            "unnamed_segment_count": int(
                segments["name"].apply(
                    lambda value: value is None
                    or (isinstance(value, float) and pd.isna(value))
                    or value == ""
                ).sum()
            ),
            "physical_segment_count": int(len(physical_ids)),
            "road_segments_by_highway": classification_summary(segments),
            "by_administrative_region": by_region,
            "missing_osm_attribute_counts": missing,
            "direction_and_duplicates": (
                "Each directed OSMnx edge is retained. Reverse edges remain separate "
                "segment_id values. physical_segment_id groups opposite directed edges "
                "only when they share the same OSM way IDs and unordered endpoint pair; "
                "it is an estimate, not a guaranteed physical-road identity."
            ),
        },
        "clipping": clipping_stats,
        "graphml": {
            "file": "cekungan_bandung_roads_source.graphml",
            "role": "unclipped_source_network",
            "description": (
                "Original OSMnx directed graph, retained as source data. Edge "
                "geometries may extend beyond the study area; clipped road inventory "
                "records are in road_segments.csv and road_segments.geojson."
            ),
        },
    }


def validate_outputs(
    output_dir: Path,
    study_area: Any,
    expected_segments: int | None,
    expected_graph_edges: int | None,
    logger: logging.Logger,
) -> dict[str, Any]:
    errors = []
    boundary_file = output_dir / "admin_boundaries.geojson"
    study_file = output_dir / "study_area.geojson"
    segments_file = output_dir / "road_segments.geojson"
    csv_file = output_dir / "road_segments.csv"
    graph_file = output_dir / "cekungan_bandung_roads_source.graphml"
    summary_file = output_dir / "road_inventory_summary.json"
    audit_file = output_dir / "boundary_geometry_audit.csv"

    try:
        reopened_boundaries = gpd.read_file(boundary_file)
        if len(reopened_boundaries) != len(REGIONS):
            errors.append(
                f"Expected {len(REGIONS)} admin areas, found {len(reopened_boundaries)}."
            )
        if set(reopened_boundaries["region_key"]) != {region.key for region in REGIONS}:
            errors.append("One or more required administrative regions are missing.")
        if not gpd.read_file(study_file).geometry.is_valid.all():
            errors.append("The exported study-area geometry is invalid.")
        if not study_area.is_valid:
            errors.append("The merged study-area geometry is invalid.")

        reopened_segments = gpd.read_file(segments_file)
        csv_segments = pd.read_csv(csv_file, low_memory=False)
        if len(reopened_segments) == 0:
            errors.append("The road network is empty.")
        if len(reopened_segments) != len(csv_segments):
            errors.append("CSV and GeoJSON segment counts do not match.")
        if reopened_segments["segment_id"].duplicated().any():
            errors.append("Road segment identifiers are not unique.")
        if "original_edge_id" not in reopened_segments:
            errors.append("Clipped records lack original directed edge identities.")
        elif reopened_segments.duplicated(
            subset=["original_edge_id", "clipped_part_id"]
        ).any():
            errors.append("Clipped directed edge-part identities are not unique.")
        if set(reopened_segments["segment_id"]) != set(csv_segments["segment_id"]):
            errors.append("CSV and GeoJSON segment identifiers do not match.")
        if expected_segments is not None and len(reopened_segments) != expected_segments:
            errors.append("Exported segment count differs from expected clipped count.")

        projected = reopened_segments.to_crs("EPSG:32748")
        projected_area = gpd.GeoSeries([study_area], crs="EPSG:4326").to_crs(
            METRIC_CRS
        ).iloc[0]
        prepared_allowed_area = prep(
            projected_area.buffer(CLIP_TOLERANCE_METERS)
        )
        invalid_geometry_count = int(
            (
                ~projected.geometry.is_valid
                | projected.geometry.is_empty
                | (projected.geometry.length <= MIN_CLIPPED_LENGTH_METERS)
                | ~projected.geometry.geom_type.isin(("LineString", "MultiLineString"))
            ).sum()
        )
        outside_count = sum(
            not prepared_allowed_area.covers(geometry)
            for geometry in projected.geometry
            if geometry is not None and not geometry.is_empty
        )
        length_mismatch_count = int(
            (
                (
                    projected.geometry.length
                    - pd.to_numeric(reopened_segments["length_m"], errors="raise")
                ).abs()
                > CLIP_TOLERANCE_METERS
            ).sum()
        )
        if invalid_geometry_count:
            errors.append(
                f"{invalid_geometry_count} road geometries are invalid, empty, "
                "non-linear, or zero-length."
            )
        if outside_count:
            errors.append(
                f"{outside_count} road geometries are not contained within the study "
                f"area within {CLIP_TOLERANCE_METERS} m."
            )
        if length_mismatch_count:
            errors.append(
                f"{length_mismatch_count} clipped lengths do not match projected "
                "geometry lengths."
            )

        audit = pd.read_csv(audit_file)
        if audit["original_edge_id"].duplicated().any():
            errors.append("Boundary audit contains duplicate original edge identities.")
        if expected_graph_edges is not None and len(audit) != expected_graph_edges:
            errors.append("Boundary audit count differs from the original graph edge count.")

        loaded_graph = ox.load_graphml(graph_file)
        if not isinstance(loaded_graph, nx.MultiDiGraph):
            errors.append("Source GraphML did not reload as a directed multigraph.")
        if expected_graph_edges is not None and loaded_graph.number_of_edges() != expected_graph_edges:
            errors.append("Source GraphML edge count differs from the downloaded network.")
        if loaded_graph.graph.get("graph_role") != "unclipped_source_network":
            errors.append("GraphML is not explicitly labeled as the untrimmed source graph.")
        with summary_file.open(encoding="utf-8") as file:
            summary = json.load(file)
        clipping = summary.get("clipping", {})
        if clipping.get("original_downloaded_edge_count") != expected_graph_edges:
            errors.append("Summary original-edge count differs from the source graph.")
    except Exception as error:
        errors.append(f"Could not reopen or validate an output: {error}")

    report = {
        "passed": not errors,
        "checks": {
            "nine_administrative_regions": len(REGIONS),
            "study_area_valid": bool(study_area.is_valid),
            "csv_geojson_counts_consistent": not any(
                "CSV and GeoJSON" in error for error in errors
            ),
            "segment_ids_unique": not any(
                "identifiers are not unique" in error for error in errors
            ),
            "road_geometries_valid": not any(
                "road geometries are invalid" in error for error in errors
            ),
            "roads_clipped_within_boundary": not any(
                "not contained within the study area" in error for error in errors
            ),
            "graphml_reopens": not any(
                "GraphML" in error or "reopen" in error for error in errors
            ),
            "directed_identities_unique": not any(
                "identities are not unique" in error for error in errors
            ),
            "clipped_lengths_recalculated": not any(
                "clipped lengths do not match" in error for error in errors
            ),
            "boundary_audit_consistent": not any(
                "Boundary audit" in error for error in errors
            ),
            "network_nonempty": not any("network is empty" in error for error in errors),
        },
        "errors": errors,
    }
    logger.info("Validation report: %s", json.dumps(report, ensure_ascii=False))
    return report


def export_network(
    graph: nx.MultiDiGraph,
    boundaries: gpd.GeoDataFrame,
    boundary_metadata: dict[str, Any],
    study_area: Any,
    stage_dir: Path,
    logger: logging.Logger,
) -> int:
    source_segments = extract_road_segments(graph)
    if source_segments.empty:
        raise InventoryError("The downloaded drivable road network is empty.")

    segments, audit, clipping_stats = clip_road_segments(source_segments, study_area)
    if segments.empty:
        raise InventoryError("No road geometry has a meaningful intersection with the study area.")
    clipping_stats["clipped_output_segment_count"] = int(len(segments))
    audit.to_csv(stage_dir / "boundary_geometry_audit.csv", index=False)
    summary = build_summary(
        graph,
        segments,
        boundaries,
        boundary_metadata,
        clipping_stats,
    )

    csv_frame = segments.drop(columns="geometry").copy()
    for field in IMPORTANT_OSM_FIELDS:
        csv_frame[field] = csv_frame[field].apply(format_osm_value)
    csv_frame["geometry_wkt"] = segments.geometry.to_wkt()
    csv_frame["geometry_crs"] = "EPSG:4326"
    csv_frame.to_csv(stage_dir / "road_segments.csv", index=False)

    geojson_segments = segments.copy()
    for field in IMPORTANT_OSM_FIELDS:
        geojson_segments[field] = geojson_segments[field].apply(format_osm_value)
    geojson_segments.to_file(
        stage_dir / "road_segments.geojson",
        driver="GeoJSON",
        index=False,
    )
    source_graph = graph.copy()
    source_graph.graph["graph_role"] = "unclipped_source_network"
    source_graph.graph["description"] = (
        "Original OSMnx graph retained as source data; edge geometries may extend "
        "outside the study area. The clipped inventory is exported separately."
    )
    ox.save_graphml(
        source_graph,
        filepath=stage_dir / "cekungan_bandung_roads_source.graphml",
    )

    (stage_dir / "road_inventory_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("Exported %d clipped directed road segments.", len(segments))
    return len(segments)


def publish_files(stage_dir: Path, output_dir: Path, filenames: tuple[str, ...]) -> None:
    """Replace completed output files together, restoring prior files on error."""
    output_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = stage_dir / ".previous"
    backup_dir.mkdir()
    existing = set()
    for filename in filenames:
        target = output_dir / filename
        if target.exists():
            shutil.copy2(target, backup_dir / filename)
            existing.add(filename)

    replaced = []
    try:
        for filename in filenames:
            os.replace(stage_dir / filename, output_dir / filename)
            replaced.append(filename)
    except OSError:
        for filename in reversed(replaced):
            target = output_dir / filename
            backup = backup_dir / filename
            if filename in existing:
                os.replace(backup, target)
            elif target.exists():
                target.unlink()
        raise


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("road_inventory")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(console)
    logger.addHandler(file_handler)
    return logger


def graph_from_cached_responses(study_area: Any) -> nx.MultiDiGraph:
    original_request = ox_overpass._overpass_request

    def cached_request(data: Any) -> dict[str, Any]:
        url = ox.settings.overpass_url.rstrip("/") + "/interpreter"
        prepared_url = str(requests.Request("GET", url, params=data).prepare().url)
        response = ox_http._retrieve_from_cache(prepared_url)
        if not isinstance(response, dict):
            raise InventoryError(
                "An Overpass response is missing from the OSMnx cache; refusing "
                "to make a network request in cache-only mode."
            )
        return response

    ox_overpass._overpass_request = cached_request
    try:
        return ox.graph_from_polygon(
            study_area,
            network_type=NETWORK_TYPE,
            simplify=True,
            retain_all=True,
            truncate_by_edge=True,
        )
    finally:
        ox_overpass._overpass_request = original_request


def close_logger(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate the Bandung Basin administrative boundaries or build an "
            "OSM drivable-road inventory."
        )
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check-boundaries",
        action="store_true",
        help="Retrieve and validate boundaries only; does not download roads.",
    )
    mode.add_argument(
        "--build",
        action="store_true",
        help="Build and validate the complete drive_service road inventory.",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Bypass saved boundary and OSMnx cache responses.",
    )
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help="Build from existing boundary and OSMnx caches without network requests.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Confirm the full road-network download without an interactive prompt.",
    )
    args = parser.parse_args()
    if args.yes and not args.build:
        parser.error("--yes is only valid with --build.")
    if args.force_refresh and not (args.check_boundaries or args.build):
        parser.error("--force-refresh requires an explicit operation.")
    if args.cache_only and not args.build:
        parser.error("--cache-only is only valid with --build.")
    if args.cache_only and args.force_refresh:
        parser.error("--cache-only cannot be combined with --force-refresh.")
    return args


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    run_log = output_dir.parent / f".{output_dir.name}_run_{os.getpid()}.log"
    logger = setup_logger(run_log)
    stage_dir: Path | None = None

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        ox.settings.use_cache = not args.force_refresh
        ox.settings.cache_folder = str(output_dir / ".cache" / "osmnx")
        ox.settings.cache_only_mode = False
        ox.settings.requests_timeout = 180
        ox.settings.log_console = True

        if args.cache_only:
            cached_inputs = [
                output_dir / ".cache" / "boundaries"
                / f"nominatim_{region.key}.json"
                for region in MAIN_REGIONS + (SUMEDANG_PARENT,)
            ] + [
                output_dir / ".cache" / "big" / "big_kecamatan_service.json",
                output_dir / ".cache" / "big" / "big_kecamatan.geojson",
            ]
            missing_inputs = [
                str(path) for path in cached_inputs if not path.is_file()
            ]
            if missing_inputs:
                raise InventoryError(
                    "Cache-only mode is missing required boundary cache files: "
                    + ", ".join(missing_inputs)
                )

        boundaries, study_area, metadata = fetch_and_validate_boundaries(
            output_dir,
            args.force_refresh,
            logger,
        )
        print_boundary_preview(boundaries, metadata, study_area)

        stage_dir = Path(
            tempfile.mkdtemp(
                prefix=f".{output_dir.name}_stage_",
                dir=output_dir.parent,
            )
        )
        write_boundary_files(boundaries, study_area, stage_dir)

        if args.check_boundaries:
            validate_boundary_exports(stage_dir, logger)
            shutil.copy2(run_log, stage_dir / "road_inventory.log")
            publish_files(
                stage_dir,
                output_dir,
                ("admin_boundaries.geojson", "study_area.geojson", "road_inventory.log"),
            )
            close_logger(logger)
            run_log.unlink(missing_ok=True)
            shutil.rmtree(stage_dir, ignore_errors=True)
            print(f"\nBoundary files saved to: {output_dir}")
            print("No road network request was made.")
            return 0

        if args.cache_only:
            print(
                "\nReconstructing the OSM road graph from the existing OSMnx cache. "
                "Cache-only mode prohibits network requests."
            )
            logger.info("Building from cached OSM responses only.")
        else:
            print(
                "\nThe next operation downloads the complete OSM "
                f"{NETWORK_TYPE!r} road network inside the validated study area. "
                "It may make multiple Overpass requests and take several minutes."
            )
        if not args.cache_only and not args.yes:
            try:
                answer = input("Continue with the full road-network download? [y/N] ")
            except EOFError:
                answer = ""
            if answer.strip().casefold() not in ("y", "yes"):
                logger.info("Full road-network download was cancelled by the user.")
                close_logger(logger)
                run_log.unlink(missing_ok=True)
                shutil.rmtree(stage_dir, ignore_errors=True)
                print("Cancelled before any road-network request.")
                return 0

        logger.info(
            "%s OSM %s network for the complete study area.",
            "Reconstructing cached" if args.cache_only else "Downloading",
            NETWORK_TYPE,
        )
        try:
            if args.cache_only:
                graph = graph_from_cached_responses(study_area)
            else:
                graph = ox.graph_from_polygon(
                    study_area,
                    network_type=NETWORK_TYPE,
                    simplify=True,
                    retain_all=True,
                    truncate_by_edge=True,
                )
        except Exception as error:
            raise InventoryError(
                "OSMnx could not retrieve the complete road network. No inventory "
                f"outputs were replaced. Cached successful requests may be reused. "
                f"Underlying error: {error}"
            ) from error

        if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
            raise InventoryError("OSMnx returned an empty road network.")

        write_boundary_files(boundaries, study_area, stage_dir)
        exported_segment_count = export_network(
            graph,
            boundaries,
            metadata,
            study_area,
            stage_dir,
            logger,
        )
        validation = validate_outputs(
            stage_dir,
            study_area,
            expected_segments=exported_segment_count,
            expected_graph_edges=graph.number_of_edges(),
            logger=logger,
        )
        summary_path = stage_dir / "road_inventory_summary.json"
        with summary_path.open(encoding="utf-8") as file:
            summary = json.load(file)
        summary["validation"] = validation
        summary["clipping"]["validation_status"] = (
            "passed" if validation["passed"] else "failed"
        )
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        shutil.copy2(run_log, stage_dir / "road_inventory.log")
        if not validation["passed"]:
            raise InventoryError(
                "Final output validation failed: " + "; ".join(validation["errors"])
            )

        publish_files(stage_dir, output_dir, OUTPUT_FILES)
        close_logger(logger)
        run_log.unlink(missing_ok=True)
        shutil.rmtree(stage_dir, ignore_errors=True)

        with (output_dir / "road_inventory_summary.json").open(encoding="utf-8") as file:
            summary = json.load(file)
        network = summary["network"]
        print("\nRoad inventory complete and validated.")
        print("Segments:", network["road_segment_count"])
        print("Directed edges:", network["directed_edge_count"])
        print("Total road length (km):", network["total_road_length_km"])
        print("Output:", output_dir)
        return 0

    except (InventoryError, requests.RequestException, OSError, ValueError) as error:
        logger.exception("Road inventory operation failed: %s", error)
        if stage_dir is not None:
            diagnostic_audit = stage_dir / "boundary_geometry_audit.csv"
            if diagnostic_audit.is_file():
                try:
                    shutil.copy2(
                        diagnostic_audit,
                        output_dir / "boundary_geometry_audit.csv",
                    )
                except OSError:
                    logger.exception("Could not preserve the boundary audit report.")
            shutil.rmtree(stage_dir, ignore_errors=True)
        close_logger(logger)
        print(f"\nERROR: {error}", file=sys.stderr)
        failure_log = output_dir / (
            "road_inventory_failed_"
            + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + ".log"
        )
        try:
            if output_dir.exists():
                shutil.copy2(run_log, failure_log)
                run_log.unlink(missing_ok=True)
                print(f"Failure log: {failure_log}", file=sys.stderr)
            else:
                print(f"Run log: {run_log}", file=sys.stderr)
        except OSError:
            print(f"Run log: {run_log}", file=sys.stderr)
        return 1
    except Exception:
        logger.exception("Unexpected road inventory failure.")
        if stage_dir is not None:
            diagnostic_audit = stage_dir / "boundary_geometry_audit.csv"
            if diagnostic_audit.is_file():
                try:
                    shutil.copy2(
                        diagnostic_audit,
                        output_dir / "boundary_geometry_audit.csv",
                    )
                except OSError:
                    logger.exception("Could not preserve the boundary audit report.")
            shutil.rmtree(stage_dir, ignore_errors=True)
        close_logger(logger)
        print(f"\nUnexpected failure. Run log: {run_log}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
