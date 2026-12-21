import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.forecasting.config import ExperimentConfig
from src.forecasting.data import experiment_ranges, load_hourly_client
from src.forecasting.metrics import forecast_metrics


def baseline_features(values, timestamps, origin, horizon):
    history = values[:origin]
    if len(history) < 168:
        raise ValueError("At least 168 historical observations are required")

    target_timestamp = pd.Timestamp(timestamps.iloc[origin + horizon - 1])
    return [
        history[-1],
        history[-24],
        history[-48],
        history[-168],
        float(np.mean(history[-24:])),
        float(np.mean(history[-168:])),
        float(np.std(history[-168:])),
        target_timestamp.hour,
        target_timestamp.day_of_week,
        horizon,
    ]


def train_gradient_boosting(values, timestamps, split_index, horizon_count):
    training_origins = range(168, split_index - horizon_count + 1)
    models = []

    for horizon in range(1, horizon_count + 1):
        rows = [
            baseline_features(values, timestamps, origin, horizon)
            for origin in training_origins
        ]
        targets = [
            values[origin + horizon - 1]
            for origin in training_origins
        ]
        model = HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.08,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=42,
        )
        model.fit(np.asarray(rows), np.asarray(targets))
        models.append(model)

    return models


def run_baselines(phase: str, clients: tuple[str, ...], windows: int | None = None):
    config = ExperimentConfig.load(PROJECT_ROOT / "config" / "selected_clients.json")
    data_dir = PROJECT_ROOT / "data" / "processed"
    results_dir = PROJECT_ROOT / "results" / "tables"
    results_dir.mkdir(parents=True, exist_ok=True)

    phase_windows = (
        config.development_windows
        if phase == "development"
        else config.final_test_windows
    )
    if windows is not None:
        phase_windows = windows

    all_predictions = []
    all_metrics = []
    reference_timestamps = None

    for client in clients:
        frame = load_hourly_client(data_dir / f"{client}_hourly.csv")
        values = frame["consumption"].to_numpy(dtype=float)
        timestamps = frame["timestamp"]

        if not np.isfinite(values).all():
            raise ValueError(f"{client}: invalid consumption values")

        ranges = experiment_ranges(
            len(frame),
            config.training_split,
            config.prediction_length,
            config.development_windows,
            config.final_test_windows,
        )
        models = train_gradient_boosting(
            values,
            timestamps,
            ranges["split_index"],
            config.prediction_length,
        )

        if phase == "development":
            start = ranges["split_index"]
            window_offset = 0
        else:
            start = ranges["final_start"]
            window_offset = config.development_windows

        test_timestamps = timestamps.iloc[
            start:start + phase_windows * config.prediction_length
        ].reset_index(drop=True)

        if reference_timestamps is None:
            reference_timestamps = test_timestamps
        elif not test_timestamps.equals(reference_timestamps):
            raise ValueError(f"{client}: {phase} timestamps do not match")

        client_predictions = []
        for window_index in range(phase_windows):
            origin = start + window_index * config.prediction_length
            actual = values[origin:origin + config.prediction_length]
            seasonal = values[
                origin - config.prediction_length:origin
            ].copy()
            gb = np.asarray([
                models[horizon - 1].predict(
                    np.asarray([baseline_features(
                        values,
                        timestamps,
                        origin,
                        horizon,
                    )])
                )[0]
                for horizon in range(1, config.prediction_length + 1)
            ])

            forecast_timestamps = timestamps.iloc[
                origin:origin + config.prediction_length
            ]
            forecast_origin = timestamps.iloc[origin - 1]
            window_number = window_offset + window_index + 1

            for horizon in range(config.prediction_length):
                row = {
                    "client": client,
                    "timestamp": forecast_timestamps.iloc[horizon],
                    "forecast_origin": forecast_origin,
                    "period": phase,
                    "window": window_number,
                    "horizon": horizon + 1,
                    "actual": float(actual[horizon]),
                    "seasonal_naive_prediction": float(seasonal[horizon]),
                    "gradient_boosting_prediction": float(gb[horizon]),
                }
                all_predictions.append(row)
                client_predictions.append(row)

        client_frame = pd.DataFrame(client_predictions)
        for model, column in (
            ("Seasonal Naive", "seasonal_naive_prediction"),
            ("Gradient Boosting", "gradient_boosting_prediction"),
        ):
            metrics = forecast_metrics(
                client_frame["actual"].to_numpy(),
                client_frame[column].to_numpy(),
            )
            all_metrics.append({
                "client": client,
                "model": model,
                "period": phase,
                "windows": phase_windows,
                "observations": len(client_frame),
                **metrics,
            })

        print(f"{client}: completed {phase_windows} {phase} windows")

    predictions = pd.DataFrame(all_predictions)
    metrics = pd.DataFrame(all_metrics)
    overall = (
        metrics.groupby(["model", "period"], as_index=False)[["MAE", "RMSE"]]
        .mean()
        .rename(columns={"MAE": "macro_MAE", "RMSE": "macro_RMSE"})
    )

    predictions.to_csv(
        results_dir / f"canonical_baselines_{phase}_predictions.csv",
        index=False,
    )
    metrics.to_csv(
        results_dir / f"canonical_baselines_{phase}_metrics.csv",
        index=False,
    )
    overall.to_csv(
        results_dir / f"canonical_baselines_{phase}_overall_metrics.csv",
        index=False,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("development", "final"))
    parser.add_argument("--windows", type=int)
    parser.add_argument("--max-clients", type=int)
    args = parser.parse_args()

    config = ExperimentConfig.load(PROJECT_ROOT / "config" / "selected_clients.json")
    clients = config.clients
    if args.max_clients is not None:
        clients = clients[:args.max_clients]

    run_baselines(args.phase, clients, args.windows)


if __name__ == "__main__":
    main()
