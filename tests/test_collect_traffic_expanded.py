import ast
import csv
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import requests

from scripts import collect_traffic_expanded as expanded


PILOT_IDS = {
    "djunjunan",
    "buahbatu",
    "setiabudi",
    "amir_machmud",
    "cibiru",
}


def legacy_constant(name):
    source_path = Path(__file__).resolve().parents[1] / "scripts" / "collect_traffic.py"
    syntax_tree = ast.parse(source_path.read_text(encoding="utf-8"))
    for node in syntax_tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name
            for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"Could not find literal {name} in the existing collector.")


class FakeResponse:
    status_code = 200
    headers = {
        "Date": "Mon, 08 Dec 2026 10:00:00 GMT",
        "Tracking-ID": "mock-tracking-id",
    }

    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeSession:
    def __init__(
        self,
        segments,
        failed_traffic_ids=(),
        failed_weather_ids=(),
        coordinates_payload=None,
    ):
        self.segments = segments
        self.failed_traffic_ids = set(failed_traffic_ids)
        self.failed_weather_ids = set(failed_weather_ids)
        self.coordinates_payload = (
            coordinates_payload
            if coordinates_payload is not None
            else {
                "coordinate": [
                    {"latitude": -6.9, "longitude": 107.6},
                    {"latitude": -6.8, "longitude": 107.7},
                ]
            }
        )
        self.request_timeouts = []

    def get(self, url, params, timeout):
        self.request_timeouts.append(timeout)
        if url == expanded.TOMTOM_URL:
            latitude, longitude = (
                float(value) for value in params["point"].split(",")
            )
            segment = next(
                item for item in self.segments
                if item["latitude"] == latitude
                and item["longitude"] == longitude
            )
            if segment["segment_id"] in self.failed_traffic_ids:
                raise requests.Timeout("mock TomTom timeout")
            return FakeResponse({
                "flowSegmentData": {
                    "currentSpeed": 24.0,
                    "freeFlowSpeed": 40.0,
                    "currentTravelTime": 120,
                    "freeFlowTravelTime": 72,
                    "frc": "FRC2",
                    "openlr": "mock-openlr",
                    "confidence": 0.9,
                    "roadClosure": False,
                    "coordinates": self.coordinates_payload,
                }
            })

        if url == expanded.WEATHER_URL:
            segment = next(
                item for item in self.segments
                if item["latitude"] == params["latitude"]
                and item["longitude"] == params["longitude"]
            )
            if segment["segment_id"] in self.failed_weather_ids:
                raise requests.ConnectionError("mock Open-Meteo failure")
            return FakeResponse({
                "latitude": segment["latitude"],
                "longitude": segment["longitude"],
                "current": {
                    "time": "2026-12-08T17:00",
                    "interval": 900,
                    "temperature_2m": 22.0,
                    "relative_humidity_2m": 80,
                    "precipitation": 0.0,
                    "rain": 0.0,
                    "wind_speed_10m": 3.0,
                },
            })
        raise AssertionError(f"Unexpected URL: {url}")


def config_text(rows):
    output = io.StringIO()
    writer = csv.DictWriter(
        output,
        fieldnames=expanded.REQUIRED_FIELDS,
    )
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def road_row(segment_id, active="true", **overrides):
    row = {
        "segment_id": segment_id,
        "segment_name": f"Road {segment_id}",
        "latitude": "-6.9",
        "longitude": "107.6",
        "active": active,
    }
    row.update(overrides)
    return row


class ExpandedCollectorTests(unittest.TestCase):
    def write_config(self, root, content):
        path = Path(root) / "roads.csv"
        path.write_text(content, encoding="utf-8")
        return path

    def test_loads_all_16_active_configured_roads_as_float_coordinates(self):
        segments = expanded.load_segments()

        self.assertEqual(len(segments), 16)
        self.assertTrue(all(isinstance(item["latitude"], float) for item in segments))
        self.assertTrue(all(isinstance(item["longitude"], float) for item in segments))
        self.assertTrue(all(
            -90 <= item["latitude"] <= 90
            and -180 <= item["longitude"] <= 180
            for item in segments
        ))

    def test_inactive_locations_are_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_config(
                directory,
                config_text([
                    road_row("active"),
                    road_row("inactive", active="false"),
                ]),
            )

            segments = expanded.load_segments(path)

        self.assertEqual([item["segment_id"] for item in segments], ["active"])

    def test_invalid_coordinates_are_rejected(self):
        invalid_rows = [
            road_row("bad-latitude", latitude="91"),
            road_row("bad-longitude", longitude="not-a-number"),
        ]
        for row in invalid_rows:
            with self.subTest(row=row["segment_id"]):
                with tempfile.TemporaryDirectory() as directory:
                    path = self.write_config(directory, config_text([row]))
                    with self.assertRaisesRegex(ValueError, "Invalid"):
                        expanded.load_segments(path)

    def test_duplicate_segment_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_config(
                directory,
                config_text([
                    road_row("duplicate"),
                    road_row("duplicate", active="false"),
                ]),
            )

            with self.assertRaisesRegex(ValueError, "Duplicate segment_id"):
                expanded.load_segments(path)

    def test_missing_required_values_are_rejected(self):
        row = road_row("missing-name", segment_name="")
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_config(directory, config_text([row]))
            with self.assertRaisesRegex(ValueError, "segment_name"):
                expanded.load_segments(path)

    def test_original_five_pilot_ids_are_preserved(self):
        configured = {
            item["segment_id"]: item for item in expanded.load_segments()
        }
        original = {
            item["id"]: item for item in legacy_constant("SEGMENTS")
        }

        self.assertTrue(PILOT_IDS.issubset(configured))
        for segment_id in PILOT_IDS:
            self.assertEqual(
                (
                    configured[segment_id]["latitude"],
                    configured[segment_id]["longitude"],
                ),
                (
                    original[segment_id]["latitude"],
                    original[segment_id]["longitude"],
                ),
            )

    def test_existing_snapshot_schema_is_unchanged(self):
        self.assertEqual(expanded.COLUMNS, legacy_constant("COLUMNS"))

    def test_api_failures_are_independent_and_each_road_gets_a_row(self):
        segments = [
            road_row("traffic-fails"),
            road_row(
                "weather-fails",
                latitude="-6.8",
                longitude="107.7",
            ),
        ]
        segments = [
            {
                **segment,
                "latitude": float(segment["latitude"]),
                "longitude": float(segment["longitude"]),
            }
            for segment in segments
        ]
        session = FakeSession(
            segments,
            failed_traffic_ids={"traffic-fails"},
            failed_weather_ids={"weather-fails"},
        )

        with tempfile.TemporaryDirectory() as directory:
            geometry_file = Path(directory) / "monitoring_road_geometry.geojson"
            with mock.patch.object(expanded, "GEOMETRY_FILE", geometry_file):
                records, summary = expanded.collect_batch(
                    session,
                    segments,
                    "mock-batch",
                    "2026-12-08T17:00:00+07:00",
                )
            from scripts.traffic_geometry import load_road_geometries

            geometries = load_road_geometries(geometry_file)

        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["traffic_status"], "error")
        self.assertEqual(records[0]["weather_status"], "success")
        self.assertEqual(records[1]["traffic_status"], "success")
        self.assertEqual(records[1]["weather_status"], "error")
        self.assertEqual(summary["configured_active_roads"], 2)
        self.assertEqual(summary["traffic_success"], 1)
        self.assertEqual(summary["traffic_failed"], 1)
        self.assertEqual(summary["weather_success"], 1)
        self.assertEqual(summary["weather_failed"], 1)
        self.assertEqual(summary["rows_appended"], 2)
        self.assertEqual(session.request_timeouts, [20, 20, 20, 20])
        self.assertEqual(set(geometries), {"weather-fails"})
        self.assertEqual(
            geometries["weather-fails"],
            [[107.6, -6.9], [107.7, -6.8]],
        )

    def test_bad_geometry_does_not_fail_valid_traffic_observation(self):
        segment = road_row("geometry-invalid")
        segment["latitude"] = float(segment["latitude"])
        segment["longitude"] = float(segment["longitude"])
        session = FakeSession(
            [segment],
            coordinates_payload={
                "coordinate": [
                    {"latitude": "bad", "longitude": 107.6},
                    {"latitude": -6.8, "longitude": 107.7},
                ]
            },
        )
        record = {"segment_id": "geometry-invalid", "segment_name": "Road"}

        with tempfile.TemporaryDirectory() as directory:
            geometry_file = Path(directory) / "monitoring_road_geometry.geojson"
            with mock.patch.object(expanded, "GEOMETRY_FILE", geometry_file):
                succeeded = expanded.collect_traffic(session, segment, record)

            self.assertFalse(geometry_file.exists())

        self.assertTrue(succeeded)
        self.assertEqual(record["traffic_status"], "success")
        self.assertEqual(record["current_speed"], 24.0)

    def test_save_records_appends_and_preserves_existing_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "traffic_snapshots.csv"
            first = {column: "" for column in expanded.COLUMNS}
            first["batch_id"] = "previous-batch"
            second = {column: "" for column in expanded.COLUMNS}
            second["batch_id"] = "new-batch"

            with (
                mock.patch.object(expanded, "OUTPUT_FILE", output),
                mock.patch.object(expanded, "DATA_DIR", Path(directory)),
            ):
                expanded.save_records([first])
                previous_content = output.read_bytes()
                expanded.save_records([second])

            self.assertTrue(output.read_bytes().startswith(previous_content))
            with output.open("r", newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([row["batch_id"] for row in rows], [
                "previous-batch",
                "new-batch",
            ])
            self.assertEqual(list(rows[0]), expanded.COLUMNS)


if __name__ == "__main__":
    unittest.main()
