import unittest

import geopandas as gpd
import networkx as nx
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPolygon,
    Point,
    Polygon,
    box,
)

from scripts.build_road_inventory import (
    MAIN_REGIONS,
    METRIC_CRS,
    clip_road_segments,
    candidate_boundary_results,
    extract_road_segments,
    line_components,
    parent_matches,
)


class RoadInventoryTests(unittest.TestCase):
    def test_boundary_candidates_require_exact_name_and_admin_polygon(self):
        polygon = Polygon([
            (107.5, -6.9),
            (107.6, -6.9),
            (107.6, -6.8),
            (107.5, -6.8),
        ])
        results = [
            {
                "name": "Kota Bandung",
                "category": "boundary",
                "type": "administrative",
                "osm_type": "relation",
                "osm_id": 123,
                "geojson": polygon.__geo_interface__,
            },
            {
                "name": "Kota Bandung",
                "category": "amenity",
                "type": "townhall",
                "osm_type": "way",
                "osm_id": 456,
                "geojson": polygon.__geo_interface__,
            },
            {
                "name": "Bandung Raya",
                "category": "boundary",
                "type": "administrative",
                "osm_type": "relation",
                "osm_id": 789,
                "geojson": polygon.__geo_interface__,
            },
        ]

        candidates = candidate_boundary_results(MAIN_REGIONS[0], results)

        self.assertEqual([candidate["osm_id"] for candidate in candidates], [123])

    def test_parent_validation_distinguishes_sumedang_from_other_regencies(self):
        from scripts.build_road_inventory import DISTRICT_REGIONS, MAIN_REGIONS

        self.assertTrue(parent_matches(DISTRICT_REGIONS[0], {"county": "Sumedang"}))
        self.assertFalse(parent_matches(DISTRICT_REGIONS[0], {"county": "Subang"}))
        self.assertTrue(parent_matches(MAIN_REGIONS[0], {"state": "Jawa Barat"}))
        self.assertFalse(parent_matches(MAIN_REGIONS[0], {"state": "Jawa Tengah"}))

    def test_reverse_edges_remain_directed_but_share_physical_id(self):
        graph = nx.MultiDiGraph(crs="EPSG:4326")
        graph.add_node(1, x=107.5, y=-6.9)
        graph.add_node(2, x=107.51, y=-6.9)
        attributes = {
            "osmid": 42,
            "highway": "secondary",
            "length": 1_100.0,
            "oneway": False,
            "geometry": LineString([(107.5, -6.9), (107.51, -6.9)]),
        }
        graph.add_edge(1, 2, **attributes)
        graph.add_edge(
            2,
            1,
            **{
                **attributes,
                "geometry": LineString([(107.51, -6.9), (107.5, -6.9)]),
            },
        )

        segments = extract_road_segments(graph)
        clipped, _, _ = clip_road_segments(
            segments,
            box(107.49, -6.91, 107.52, -6.89),
        )

        self.assertEqual(len(segments), 2)
        self.assertEqual(clipped["segment_id"].nunique(), 2)
        self.assertEqual(clipped["original_edge_id"].nunique(), 2)
        self.assertEqual(set(clipped["oneway"]), {False})
        self.assertEqual(set(clipped["osmid"]), {42})
        self.assertEqual(segments["physical_segment_id"].nunique(), 1)
        self.assertEqual(clipped["physical_segment_id"].nunique(), 1)

    def test_clipping_keeps_inside_and_boundary_portions_and_excludes_external(self):
        segments = gpd.GeoDataFrame(
            [
                self._segment("inside", LineString([(2, 2), (8, 2)])),
                self._segment("crossing", LineString([(-5, 5), (5, 5)])),
                self._segment("far_crossing", LineString([(-200, 5), (5, 5)])),
                self._segment("outside", LineString([(-5, 12), (15, 12)])),
            ],
            geometry="geometry",
            crs=METRIC_CRS,
        )

        clipped, audit, stats = clip_road_segments(segments, box(0, 0, 10, 10))

        self.assertEqual(
            set(clipped["original_edge_id"]),
            {"inside", "crossing", "far_crossing"},
        )
        self.assertEqual(
            audit.set_index("original_edge_id").loc["inside", "classification"],
            "fully_inside",
        )
        self.assertEqual(
            audit.set_index("original_edge_id").loc["crossing", "classification"],
            "crossing_study_area_boundary",
        )
        self.assertEqual(
            audit.set_index("original_edge_id").loc["outside", "classification"],
            "fully_outside",
        )
        self.assertEqual(stats["fully_external_edge_count_excluded"], 1)
        self.assertEqual(stats["edges_exceeding_original_100m_validation_buffer"], 1)
        self.assertTrue(all(box(0, 0, 10, 10).covers(geometry) for geometry in clipped.geometry))
        self.assertAlmostEqual(clipped.set_index("original_edge_id").loc["crossing", "length_m"], 5)

    def test_disconnected_clipped_parts_get_stable_distinct_ids(self):
        segments = gpd.GeoDataFrame(
            [
                self._segment(
                    "split",
                    LineString([(-5, 5), (35, 5)]),
                )
            ],
            geometry="geometry",
            crs=METRIC_CRS,
        )
        area = MultiPolygon([box(0, 0, 10, 10), box(20, 0, 30, 10)])

        clipped, audit, stats = clip_road_segments(segments, area)
        repeated, _, _ = clip_road_segments(segments, area)

        self.assertEqual(len(clipped), 2)
        self.assertEqual(clipped["segment_id"].tolist(), repeated["segment_id"].tolist())
        self.assertEqual(clipped["clipped_part_id"].tolist(), [1, 2])
        self.assertEqual(audit.iloc[0]["clipped_part_count"], 2)
        self.assertEqual(stats["split_original_edge_count"], 1)
        self.assertEqual(stats["split_output_component_count"], 2)

    def test_geometry_collection_intersection_keeps_only_line_components(self):
        collection = GeometryCollection(
            [LineString([(0, 0), (1, 1)]), Point(2, 2)]
        )
        segments = gpd.GeoDataFrame(
            [
                self._segment(
                    "mixed",
                    MultiLineString(
                        [
                            [(-5, 5), (15, 5)],
                            [(10, 10), (15, 15)],
                        ]
                    ),
                )
            ],
            geometry="geometry",
            crs=METRIC_CRS,
        )

        lines = line_components(collection)
        clipped, _, _ = clip_road_segments(segments, box(0, 0, 10, 10))

        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0].geom_type, "LineString")
        self.assertEqual(len(clipped), 1)
        self.assertEqual(clipped.geometry.iloc[0].geom_type, "LineString")
        self.assertAlmostEqual(clipped["length_m"].iloc[0], 10)

    @staticmethod
    def _segment(edge_id, geometry):
        return {
            "segment_id": edge_id,
            "original_edge_id": edge_id,
            "u": f"{edge_id}-u",
            "v": f"{edge_id}-v",
            "key": "0",
            "osmid": 42,
            "name": "Test Road",
            "highway": "secondary",
            "oneway": False,
            "length_m": geometry.length,
            "geometry": geometry,
        }


if __name__ == "__main__":
    unittest.main()
