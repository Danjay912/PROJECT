import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecasting.config import ExperimentConfig
from src.forecasting.metrics import forecast_metrics
from src.forecasting.validation import validate_aligned_actuals


class SharedUtilitiesTests(unittest.TestCase):
    def test_forecast_metrics(self):
        metrics = forecast_metrics(
            np.array([1.0, 3.0]),
            np.array([2.0, 1.0]),
        )

        self.assertEqual(metrics["MAE"], 1.5)
        self.assertAlmostEqual(metrics["RMSE"], np.sqrt(2.5))

    def test_forecast_metrics_reject_shape_mismatch(self):
        with self.assertRaises(ValueError):
            forecast_metrics(np.array([1.0]), np.array([1.0, 2.0]))

    def test_validate_aligned_actuals_checks_each_model(self):
        frame = pd.DataFrame(
            {
                "timestamp": pd.date_range("2020-01-01", periods=3, freq="h"),
                "actual_chronos": [1.0, 2.0, 3.0],
                "actual_first": [1.0, 2.0, 3.0],
                "actual_second": [1.0, 99.0, 3.0],
                "window_chronos": [1, 1, 1],
            }
        )

        with self.assertRaisesRegex(ValueError, "actual_second"):
            validate_aligned_actuals(
                frame,
                ["actual_chronos", "actual_first", "actual_second"],
                "actual_chronos",
                "TEST",
            )

    def test_experiment_config_load(self):
        raw = """{
            "clients": ["MT_329"],
            "prediction_length": 24,
            "training_split": 0.8,
            "development_windows": 30,
            "final_test_windows": 30,
            "chronos_context_hours": 672
        }"""

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(raw, encoding="utf-8")
            config = ExperimentConfig.load(path)

        self.assertEqual(config.clients, ("MT_329",))
        self.assertEqual(config.prediction_length, 24)


if __name__ == "__main__":
    unittest.main()
