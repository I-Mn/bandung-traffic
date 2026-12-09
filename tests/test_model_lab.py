import unittest

import numpy as np
import pandas as pd

from model_lab_utils import (
    episode_balanced_metrics,
    grouped_regression_metrics,
    regression_metrics,
    validate_prediction_schema,
)


class ModelLabMetricTests(unittest.TestCase):
    def test_metrics_compute_residual_bias_and_error_quantiles(self):
        result = regression_metrics([1, 2, 4], [2, 2, 2])

        self.assertEqual(result["observations"], 3)
        self.assertAlmostEqual(result["MAE"], 1.0)
        self.assertAlmostEqual(result["bias"], 1.0 / 3)
        self.assertAlmostEqual(result["median_absolute_error"], 1.0)
        self.assertAlmostEqual(result["p90_absolute_error"], 1.8)

    def test_missing_and_non_finite_pairs_are_excluded(self):
        result = regression_metrics(
            [1.0, np.nan, 3.0, np.inf],
            [1.5, 2.0, 2.0, 3.0],
        )

        self.assertEqual(result["observations"], 2)
        self.assertAlmostEqual(result["MAE"], 0.75)

    def test_empty_and_constant_target_return_safe_r2(self):
        empty = regression_metrics([], [])
        constant = regression_metrics([2, 2, 2], [1, 2, 3])

        self.assertEqual(empty["observations"], 0)
        self.assertIsNone(empty["MAE"])
        self.assertIsNone(empty["R2"])
        self.assertIsNone(constant["R2"])

    def test_subgroup_aggregation_includes_observation_counts(self):
        frame = pd.DataFrame({
            "road": ["a", "a", "b", "b"],
            "actual": [1.0, 2.0, 2.0, np.nan],
            "prediction": [1.0, 1.0, 1.0, 2.0],
        })

        result = grouped_regression_metrics(
            frame, "road", "actual", "prediction"
        ).set_index("road")

        self.assertEqual(result.loc["a", "observations"], 2)
        self.assertEqual(result.loc["b", "observations"], 1)

    def test_empty_subgroups_return_an_empty_metric_table(self):
        frame = pd.DataFrame(columns=["road", "actual", "prediction"])

        result = grouped_regression_metrics(
            frame, "road", "actual", "prediction"
        )

        self.assertTrue(result.empty)
        self.assertIn("observations", result.columns)

    def test_episode_balanced_metrics_weight_episodes_equally(self):
        frame = pd.DataFrame({
            "episode": ["short", "long", "long", "long"],
            "actual": [10.0, 10.0, 10.0, 10.0],
            "prediction": [0.0, 10.0, 10.0, 10.0],
        })

        result = episode_balanced_metrics(
            frame, "episode", "actual", "prediction"
        )

        self.assertEqual(result["episodes"], 2)
        self.assertEqual(result["observations"], 4)
        self.assertAlmostEqual(result["MAE"], 5.0)
        self.assertAlmostEqual(result["RMSE"], np.sqrt(50.0))

    def test_missing_episode_columns_are_reported(self):
        with self.assertRaisesRegex(ValueError, "Missing episode metric columns"):
            episode_balanced_metrics(
                pd.DataFrame({"actual": [1]}),
                "episode",
                "actual",
                "prediction",
            )

    def test_prediction_schema_validation_reports_missing_fields(self):
        missing = validate_prediction_schema(
            pd.DataFrame(columns=["timestamp", "segment_id"]),
            ["timestamp", "segment_id", "target"],
        )

        self.assertEqual(missing, ["target"])


if __name__ == "__main__":
    unittest.main()
