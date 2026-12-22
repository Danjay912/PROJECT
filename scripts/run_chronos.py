import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.forecasting.config import ExperimentConfig
from src.forecasting.data import experiment_ranges, load_hourly_client
from src.forecasting.metrics import forecast_metrics
from src.forecasting.chronos import forecast_quantiles, load_chronos_pipeline


def run_chronos(
    phase: str,
    clients: tuple[str, ...],
    windows: int | None,
    output_dir: Path,
    device_map: str,
):
    config = ExperimentConfig.load(PROJECT_ROOT / "config" / "selected_clients.json")
    data_dir = PROJECT_ROOT / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    phase_windows = (
        config.development_windows
        if phase == "development"
        else config.final_test_windows
    )
    if windows is not None:
        phase_windows = windows

    pipeline = load_chronos_pipeline(device_map=device_map)
    all_predictions = []
    all_metrics = []
    reference_timestamps = None

    for client in clients:
        frame = load_hourly_client(data_dir / f"{client}_hourly.csv")
        values = frame["consumption"].to_numpy(dtype=np.float32)
        timestamps = frame["timestamp"]

        ranges = experiment_ranges(
            len(frame),
            config.training_split,
            config.prediction_length,
            config.development_windows,
            config.final_test_windows,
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
            forecast_start = start + window_index * config.prediction_length
            context_start = forecast_start - config.chronos_context_hours
            if context_start < 0:
                raise ValueError(
                    f"{client}: insufficient Chronos context for window {window_index + 1}"
                )

            context = values[context_start:forecast_start].copy()
            lower_10, prediction, upper_90 = forecast_quantiles(
                pipeline,
                context,
                config.prediction_length,
            )
            actual = values[
                forecast_start:forecast_start + config.prediction_length
            ]
            forecast_timestamps = timestamps.iloc[
                forecast_start:forecast_start + config.prediction_length
            ]
            forecast_origin = timestamps.iloc[forecast_start - 1]

            for horizon in range(config.prediction_length):
                actual_value = float(actual[horizon])
                predicted_value = float(prediction[horizon])
                client_predictions.append({
                    "client": client,
                    "timestamp": forecast_timestamps.iloc[horizon],
                    "forecast_origin": forecast_origin,
                    "period": phase,
                    "window": window_offset + window_index + 1,
                    "horizon": horizon + 1,
                    "actual": actual_value,
                    "prediction": predicted_value,
                    "residual": actual_value - predicted_value,
                    "lower_10": float(lower_10[horizon]),
                    "upper_90": float(upper_90[horizon]),
                })

        frame = pd.DataFrame(client_predictions)
        metrics = forecast_metrics(
            frame["actual"].to_numpy(),
            frame["prediction"].to_numpy(),
        )
        all_predictions.append(frame)
        all_metrics.append({
            "client": client,
            "model": "Frozen Chronos-2",
            "period": phase,
            "forecast_windows": phase_windows,
            "observations": len(frame),
            **metrics,
        })
        print(f"{client}: completed {phase_windows} {phase} windows")

    predictions = pd.concat(all_predictions, ignore_index=True)
    predictions.to_csv(output_dir / f"canonical_chronos_{phase}_predictions.csv", index=False)
    pd.DataFrame(all_metrics).to_csv(
        output_dir / f"canonical_chronos_{phase}_metrics.csv",
        index=False,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("development", "final"))
    parser.add_argument("--windows", type=int)
    parser.add_argument("--max-clients", type=int)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / ".generated_chronos",
    )
    parser.add_argument("--device-map", default="cpu")
    args = parser.parse_args()

    config = ExperimentConfig.load(PROJECT_ROOT / "config" / "selected_clients.json")
    clients = config.clients
    if args.max_clients is not None:
        clients = clients[:args.max_clients]

    run_chronos(
        args.phase,
        clients,
        args.windows,
        args.output_dir,
        args.device_map,
    )


if __name__ == "__main__":
    main()
