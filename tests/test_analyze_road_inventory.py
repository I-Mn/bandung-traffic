import unittest

import geopandas as gpd
import numpy as np
from shapely.geometry import LineString, box

from scripts.analyze_road_inventory import (
    METRIC_CRS,
    audit_direction_and_physical_roads,
    calculate_administrative_distribution,
    estimate_parallel_candidates,
    normalize_highway_class,
    normalized_geometry_keys,
    parse_osm_ids,
    summarize_classification,
)


class RoadInventoryAnalysisTests(unittest.TestCase):
    def test_osm_values_and_highway_lists_are_normalized(self):
        self.assertEqual(parse_osm_ids("[42, 17]"), ["42", "17"])
        self.assertEqual(parse_osm_ids(42), ["42"])
        self.assertEqual(
            normalize_highway_class('["secondary", "primary"]'),
            "primary;secondary",
        )
        self.assertEqual(normalize_highway_class(np.array(["residential"])), "residential")

    def test_class_summary_reconciles_directed_rows_and_lengths(self):
        roads = gpd.GeoDataFrame(
            [
                {
                    "highway": "secondary",
                    "original_osmid": "[10, 11]",
                    "length_m": 40.0,
                    "geometry": LineString([(0, 0), (40, 0)]),
                },
                {
                    "highway": '["secondary", "primary"]',
                    "original_osmid": "12",
                    "length_m": 60.0,
                    "geometry": LineString([(0, 10), (60, 10)]),
                },
            ],
            geometry="geometry",
            crs=METRIC_CRS,
        )

        result = summarize_classification(roads)

        self.assertEqual(result["segment_count"].sum(), 2)
        self.assertAlmostEqual(result["directed_length_m"].sum(), 100)
        self.assertAlmostEqual(result["share_of_total_directed_length_pct"].sum(), 100)
        self.assertEqual(set(result["unique_osm_way_id_count"]), {1, 2})

    def test_administrative_attribution_splits_boundary_crossing_length(self):
        roads = gpd.GeoDataFrame(
            [
                {
                    "segment_id": "crossing",
                    "highway_class": "primary",
                    "geometry": LineString([(10, 50), (90, 50)]),
                    "length_m": 80.0,
                }
            ],
            geometry="geometry",
            crs=METRIC_CRS,
        )
        boundaries = gpd.GeoDataFrame(
            [
                {
                    "region_key": "west",
                    "region_name": "West",
                    "geometry": box(0, 0, 50, 100),
                },
                {
                    "region_key": "east",
                    "region_name": "East",
                    "geometry": box(50, 0, 100, 100),
                },
            ],
            geometry="geometry",
            crs=METRIC_CRS,
        )

        table, metrics = calculate_administrative_distribution(roads, boundaries)
        totals = table.loc[table["row_type"] == "total"].set_index("region_key")

        self.assertAlmostEqual(totals.loc["west", "directed_length_m"], 40)
        self.assertAlmostEqual(totals.loc["east", "directed_length_m"], 40)
        self.assertEqual(metrics["region_count"], 2)
        self.assertAlmostEqual(metrics["aggregate_region_directed_length_m"], 80)

    def test_reverse_direction_pairs_are_not_counted_as_physical_roads_twice(self):
        roads = gpd.GeoDataFrame(
            [
                {
                    "segment_id": "forward",
                    "original_edge_id": "1:2:0",
                    "physical_segment_id": "physical-1",
                    "u": "1",
                    "v": "2",
                    "osmid": 42,
                    "original_osmid": "42",
                    "highway": "primary",
                    "length_m": 10.0,
                    "geometry": LineString([(0, 0), (10, 0)]),
                },
                {
                    "segment_id": "reverse",
                    "original_edge_id": "2:1:0",
                    "physical_segment_id": "physical-1",
                    "u": "2",
                    "v": "1",
                    "osmid": 42,
                    "original_osmid": "42",
                    "highway": "primary",
                    "length_m": 10.0,
                    "geometry": LineString([(10, 0), (0, 0)]),
                },
            ],
            geometry="geometry",
            crs=METRIC_CRS,
        )
        roads["_geometry_key"] = normalized_geometry_keys(roads.geometry)

        result = audit_direction_and_physical_roads(roads, roads)

        self.assertEqual(result["potential_reverse_direction_pair_count"], 1)
        self.assertEqual(result["exact_duplicate_geometry_excess_segment_count"], 1)
        self.assertEqual(result["directed_length_m"], 20)
        self.assertEqual(result["geometry_deduplicated_length_m"], 10)

    def test_parallel_road_candidates_require_separate_nearby_major_ways(self):
        roads = gpd.GeoDataFrame(
            [
                {
                    "segment_id": "road-a",
                    "physical_segment_id": "physical-a",
                    "original_osmid": "101",
                    "highway": "primary",
                    "name": np.array(["Alpha Road"]),
                    "geometry": LineString([(0, 0), (100, 0)]),
                },
                {
                    "segment_id": "road-b",
                    "physical_segment_id": "physical-b",
                    "original_osmid": "102",
                    "highway": "primary",
                    "name": np.array(["Beta Road"]),
                    "geometry": LineString([(0, 10), (100, 10)]),
                },
            ],
            geometry="geometry",
            crs=METRIC_CRS,
        )
        roads["_geometry_key"] = normalized_geometry_keys(roads.geometry)

        result = estimate_parallel_candidates(roads)

        self.assertEqual(result["candidate_pair_count"], 1)
        self.assertEqual(result["sample_pairs"][0]["centerline_distance_m"], 10)
        self.assertEqual(result["sample_pairs"][0]["name_a"], "Alpha Road")
        self.assertEqual(result["sample_pairs"][0]["name_b"], "Beta Road")


if __name__ == "__main__":
    unittest.main()
