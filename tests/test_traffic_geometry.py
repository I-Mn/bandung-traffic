import tempfile
import unittest
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

from scripts.traffic_geometry import (
    AMBER,
    GRAY,
    GREEN,
    RED,
    build_traffic_map_records,
    load_road_geometries,
    save_missing_road_geometry,
    tomtom_coordinates_to_path,
    traffic_map_state,
)


ROOT = Path(__file__).resolve().parents[1]


class TomTomGeometryTests(unittest.TestCase):
    def test_missing_coordinates_return_no_path(self):
        self.assertIsNone(tomtom_coordinates_to_path({}))
        self.assertIsNone(tomtom_coordinates_to_path({
            "coordinates": {"coordinate": []}
        }))

    def test_missing_geometry_does_not_create_sidecar(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "monitoring_road_geometry.geojson"
            self.assertIsNone(save_missing_road_geometry(
                "road-a", "Road A", {}, path=path
            ))
            self.assertFalse(path.exists())

    def test_malformed_coordinates_are_rejected(self):
        malformed = [
            {"coordinates": []},
            {"coordinates": {"coordinate": "not-a-list"}},
            {"coordinates": {"coordinate": [{"latitude": -6.9}]}},
            {"coordinates": {"coordinate": [
                {"latitude": "nan", "longitude": 107.6},
                {"latitude": -6.8, "longitude": 107.7},
            ]}},
        ]
        for flow_segment_data in malformed:
            with self.subTest(flow_segment_data=flow_segment_data):
                with self.assertRaises(ValueError):
                    tomtom_coordinates_to_path(flow_segment_data)

    def test_tomtom_latitude_longitude_are_converted_to_geojson_order(self):
        path = tomtom_coordinates_to_path({
            "coordinates": {
                "coordinate": [
                    {"latitude": -6.9, "longitude": 107.6},
                    {"latitude": -6.8, "longitude": 107.7},
                ]
            }
        })

        self.assertEqual(path, [[107.6, -6.9], [107.7, -6.8]])

    def test_existing_geometry_is_reused_instead_of_overwritten(self):
        flow = {
            "coordinates": {
                "coordinate": [
                    {"latitude": -6.9, "longitude": 107.6},
                    {"latitude": -6.8, "longitude": 107.7},
                ]
            }
        }
        replacement = {
            "coordinates": "malformed but ignored because the path exists"
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "monitoring_road_geometry.geojson"
            self.assertTrue(save_missing_road_geometry(
                "road-a", "Road A", flow, path=path
            ))
            self.assertFalse(save_missing_road_geometry(
                "road-a", "Road A", replacement, path=path
            ))

            self.assertEqual(
                load_road_geometries(path)["road-a"],
                [[107.6, -6.9], [107.7, -6.8]],
            )

    def test_geometry_matches_by_segment_id_and_missing_path_keeps_point(self):
        roads = [
            {
                "segment_id": "road-a",
                "segment_name": "Road A",
                "latitude": -6.9,
                "longitude": 107.6,
            },
            {
                "segment_id": "road-b",
                "segment_name": "Road B",
                "latitude": -6.8,
                "longitude": 107.7,
            },
        ]
        observations = {
            "road-a": {
                "traffic_freshness": "fresh",
                "speed": 20,
                "free_flow": 40,
                "speed_ratio": 0.5,
                "last_success_at": "2026-12-09T01:00:00+07:00",
            },
            "road-b": {
                "traffic_freshness": "unavailable",
                "speed": None,
                "free_flow": None,
                "speed_ratio": None,
                "last_success_at": None,
            },
        }

        records = build_traffic_map_records(
            roads,
            observations,
            {"road-a": [[107.61, -6.91], [107.62, -6.92]]},
        )

        self.assertEqual(records[0]["path"], [[107.61, -6.91], [107.62, -6.92]])
        self.assertIsNone(records[1]["path"])
        self.assertEqual(records[0]["point"], [107.6, -6.9])
        self.assertEqual(records[0]["traffic_status"], "Macet berat")
        self.assertEqual(records[1]["traffic_status"], "Tidak tersedia")

    def test_all_traffic_color_states(self):
        cases = [
            ({"traffic_freshness": "fresh", "speed_ratio": 0.59}, RED),
            ({"traffic_freshness": "fresh", "speed_ratio": 0.60}, AMBER),
            ({"traffic_freshness": "fresh", "speed_ratio": 0.849}, AMBER),
            ({"traffic_freshness": "fresh", "speed_ratio": 0.85}, GREEN),
            ({"traffic_freshness": "stale", "speed_ratio": 0.95}, GRAY),
            ({"traffic_freshness": "unavailable", "speed_ratio": None}, GRAY),
        ]
        for observation, expected_color in cases:
            with self.subTest(observation=observation):
                _, color = traffic_map_state(observation)
                self.assertEqual(color, expected_color)

    def test_dashboard_render_does_not_make_api_requests(self):
        with mock.patch(
            "requests.sessions.Session.request",
            side_effect=AssertionError("Unexpected external request"),
        ) as request:
            app = AppTest.from_file(str(ROOT / "app_forecast.py")).run(timeout=20)

        self.assertEqual(len(app.exception), 0)
        request.assert_not_called()

    def test_dashboard_shows_fallback_notice_when_geometry_is_incomplete(self):
        partial_geometries = {
            "djunjunan": [[107.58, -6.89], [107.59, -6.89]],
        }
        with (
            mock.patch(
                "requests.sessions.Session.request",
                side_effect=AssertionError("Unexpected external request"),
            ) as request,
            mock.patch(
                "scripts.traffic_geometry.load_road_geometries",
                return_value=partial_geometries,
            ),
        ):
            app = AppTest.from_file(str(ROOT / "app_forecast.py")).run(timeout=20)

        self.assertEqual(len(app.exception), 0)
        request.assert_not_called()
        self.assertTrue(any(
            "titik belum memiliki geometri TomTom" in str(element.value)
            for element in app.info
        ))


if __name__ == "__main__":
    unittest.main()
