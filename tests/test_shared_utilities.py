import tempfile
import unittest
import importlib.util
import contextlib
import io
from importlib.machinery import SourceFileLoader
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecasting.config import ExperimentConfig
from src.forecasting.data import experiment_ranges
from src.forecasting.metrics import forecast_metrics
from src.forecasting.validation import validate_aligned_actuals
from src.forecasting.validation import validate_prediction_completeness
from scripts.prepare_data import prepare_selected_clients
from src.forecasting.adapters import (
    ResidualBuffer,
    create_residual_records,
    snapshot_before_completed_window,
    add_completed_window,
    fit_ridge_correction,
    fit_horizon_bias_correction,
)
from src.forecasting.statistics import moving_block_resample
from src.forecasting.chronos import forecast_quantiles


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

        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "actual_second"):
                validate_aligned_actuals(
                    frame,
                    ["actual_chronos", "actual_first", "actual_second"],
                    "actual_chronos",
                    "TEST",
                )

    def test_prediction_completeness_accepts_complete_windows(self):
        frame = pd.DataFrame({
            "timestamp": pd.date_range("2020-01-01", periods=48, freq="h"),
            "actual": np.arange(48),
            "prediction": np.arange(48),
            "window": np.repeat([1, 2], 24),
        })

        validate_prediction_completeness(
            frame,
            expected_rows=48,
            prediction_length=24,
            expected_windows=2,
            prediction_columns=["prediction"],
        )

    def test_prediction_completeness_rejects_incomplete_window(self):
        frame = pd.DataFrame({
            "timestamp": pd.date_range("2020-01-01", periods=47, freq="h"),
            "actual": np.arange(47),
            "prediction": np.arange(47),
            "window": np.repeat([1, 2], [24, 23]),
        })

        with self.assertRaisesRegex(ValueError, "Expected 48 rows"):
            validate_prediction_completeness(
                frame,
                expected_rows=48,
                prediction_length=24,
                expected_windows=2,
                prediction_columns=["prediction"],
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

    def test_prepare_selected_clients_smoke_with_repository_data(self):
        root = Path(__file__).resolve().parents[1]
        raw = root / "data" / "raw" / "LD2011_2014.txt"
        if not raw.exists():
            self.skipTest("raw dataset not present")

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            summary = prepare_selected_clients(
                raw,
                directory / "processed",
                directory / "summary.csv",
                root / "config" / "selected_clients.json",
            )
            self.assertEqual(len(summary), 6)
            self.assertEqual(
                len(list((directory / "processed").glob("*_hourly.csv"))),
                6,
            )

    def test_experiment_ranges(self):
        ranges = experiment_ranges(
            observation_count=3000,
            training_split=0.8,
            prediction_length=24,
            development_windows=2,
            final_test_windows=2,
        )

        self.assertEqual(ranges["split_index"], 2400)
        self.assertEqual(ranges["final_start"], 2448)
        self.assertEqual(ranges["final_end"], 2496)

    def test_residual_buffer_does_not_include_current_window_automatically(self):
        buffer = ResidualBuffer(max_records=4)
        buffer.add_completed([1, 2])

        training_snapshot = buffer.snapshot()
        buffer.add_completed([3, 4])

        self.assertEqual(training_snapshot, [1, 2])
        self.assertEqual(buffer.snapshot(), [1, 2, 3, 4])

    def test_residual_buffer_retains_only_latest_records(self):
        buffer = ResidualBuffer(max_records=3)
        buffer.add_completed([1, 2, 3, 4])

        self.assertEqual(buffer.snapshot(), [2, 3, 4])

    def test_adapter_history_is_not_mutated_until_completed_window_is_added(self):
        buffer = ResidualBuffer(max_records=10)
        buffer.add_completed([{"residual": 1.0}])

        training_snapshot = snapshot_before_completed_window(buffer)
        current_window_not_added = buffer.snapshot()
        add_completed_window(
            buffer,
            [{"residual": 2.0}, {"residual": 3.0}],
        )

        self.assertEqual(training_snapshot, [{"residual": 1.0}])
        self.assertEqual(current_window_not_added, [{"residual": 1.0}])
        self.assertEqual(
            buffer.snapshot(),
            [{"residual": 1.0}, {"residual": 2.0}, {"residual": 3.0}],
        )

    def test_residual_records_use_current_actuals_for_completed_records_only(self):
        timestamps = pd.date_range("2020-01-01", periods=2, freq="h")
        records = create_residual_records(
            actual=np.array([10.0, 20.0]),
            lower=np.array([7.0, 17.0]),
            prediction=np.array([8.0, 18.0]),
            upper=np.array([9.0, 19.0]),
            timestamps=timestamps,
        )

        self.assertEqual([record["residual"] for record in records], [2.0, 2.0])
        self.assertEqual([record["horizon"] for record in records], [1, 2])

    def test_residual_records_reset_horizon_for_each_24_hour_window(self):
        timestamps = pd.date_range("2020-01-01", periods=48, freq="h")
        records = create_residual_records(
            actual=np.arange(48),
            lower=np.zeros(48),
            prediction=np.zeros(48),
            upper=np.ones(48),
            timestamps=timestamps,
        )

        horizons = [record["horizon"] for record in records]
        self.assertEqual(horizons[:24], list(range(1, 25)))
        self.assertEqual(horizons[24:], list(range(1, 25)))

    def test_ridge_and_horizon_bias_adapter_helpers(self):
        records = [
            {
                "horizon": 1,
                "features": [1.0, 1.0, 1, 0.0, 1.0, 0.0, 1.0],
                "residual": 1.0,
            },
            {
                "horizon": 2,
                "features": [2.0, 1.0, 2, 0.0, 1.0, 0.0, 1.0],
                "residual": 3.0,
            },
        ]

        ridge = fit_ridge_correction(
            records,
            [[1.5, 1.0, 1, 0.0, 1.0, 0.0, 1.0]],
        )
        horizon_bias = fit_horizon_bias_correction(records)

        self.assertEqual(ridge.shape, (1,))
        self.assertEqual(horizon_bias.loc[1], 1.0)
        self.assertEqual(horizon_bias.loc[2], 3.0)

    def test_moving_block_resample_length_and_reproducibility(self):
        values = np.arange(10)
        first = moving_block_resample(
            values,
            block_length=3,
            rng=np.random.default_rng(42),
        )
        second = moving_block_resample(
            values,
            block_length=3,
            rng=np.random.default_rng(42),
        )

        self.assertEqual(len(first), len(values))
        np.testing.assert_array_equal(first, second)

    def test_chronos_quantile_projection(self):
        class Array:
            def __init__(self, values):
                self.values = values

            def numpy(self):
                return self.values

        class Pipeline:
            def predict_quantiles(self, **kwargs):
                values = np.array([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])
                return ([Array(values)], np.array([0.0, 0.0]))

        lower, median, upper = forecast_quantiles(
            Pipeline(),
            np.array([1.0]),
            2,
        )

        np.testing.assert_array_equal(lower, [1.0, 4.0])
        np.testing.assert_array_equal(median, [2.0, 5.0])
        np.testing.assert_array_equal(upper, [3.0, 6.0])

    def test_bootstrap_script_uses_shared_resampling_equivalently(self):
        root = Path(__file__).resolve().parents[1]
        script = root / "notebooks" / "39_paired_block_bootstrap.py"
        loader = SourceFileLoader("paired_block_bootstrap_resample", str(script))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        if spec is None:
            self.fail("Could not load bootstrap script")

        module = importlib.util.module_from_spec(spec)
        loader.exec_module(module)

        values = np.arange(30)
        script_sample = module.moving_block_bootstrap(
            values,
            3,
            np.random.default_rng(42),
        )
        shared_sample = moving_block_resample(
            values,
            3,
            np.random.default_rng(42),
        )

        np.testing.assert_array_equal(script_sample, shared_sample)

    def test_bootstrap_loads_all_supported_client_layouts(self):
        root = Path(__file__).resolve().parents[1]
        script = root / "notebooks" / "39_paired_block_bootstrap.py"
        loader = SourceFileLoader("paired_block_bootstrap", str(script))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        if spec is None:
            self.fail("Could not load bootstrap script")

        module = importlib.util.module_from_spec(spec)
        loader.exec_module(module)

        for client in module.CLIENTS:
            with self.subTest(client=client):
                frame = module.load_client_predictions(client)
                self.assertEqual(len(frame), 720)
                self.assertEqual(frame.groupby("window_chronos").size().nunique(), 1)


if __name__ == "__main__":
    unittest.main()
