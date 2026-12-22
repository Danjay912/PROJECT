import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.forecasting.metrics import forecast_metrics


CLIENTS = ["MT_329", "MT_283", "MT_171", "MT_263", "MT_312", "MT_158"]


def load_frame(directory: Path, filename: str) -> pd.DataFrame:
    path = directory / filename
    if not path.exists():
        raise FileNotFoundError(path)

    frame = pd.read_csv(path)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="raise")
    duplicate_columns = ["client", "timestamp"] if "client" in frame else ["timestamp"]
    if frame.duplicated(duplicate_columns).any():
        raise ValueError(f"Duplicate records in {filename}")
    return frame.sort_values(duplicate_columns).reset_index(drop=True)


def add_results(results, client, chronos, baselines, ridge, bias):
    reference = chronos[["timestamp", "actual"]]
    for name, frame in (
        ("Baselines", baselines),
        ("Ridge", ridge),
        ("Horizon Bias", bias),
    ):
        aligned = reference.merge(
            frame[["timestamp", "actual"]],
            on="timestamp",
            how="outer",
            suffixes=("_reference", "_other"),
            indicator=True,
        )
        if not (aligned["_merge"] == "both").all():
            raise ValueError(f"Timestamp mismatch: {client}, {name}")
        if not np.allclose(
            aligned["actual_reference"],
            aligned["actual_other"],
            rtol=1e-7,
            atol=1e-5,
        ):
            raise ValueError(f"Actual-value mismatch: {client}, {name}")

    comparisons = [
        ("Frozen Chronos-2", "prediction", chronos),
        ("Seasonal Naive", "seasonal_naive_prediction", baselines),
        ("Gradient Boosting", "gradient_boosting_prediction", baselines),
        ("Ridge Adapter", "corrected_prediction", ridge),
        ("Horizon Bias Adapter", "corrected_prediction", bias),
    ]
    for model, prediction_column, frame in comparisons:
        if prediction_column not in frame:
            raise ValueError(f"{client}: missing {prediction_column}")
        metrics = forecast_metrics(
            chronos["actual"].to_numpy(),
            frame[prediction_column].to_numpy(),
        )
        results.append({
            "client": client,
            "model": model,
            "observations": len(chronos),
            **metrics,
        })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "tables",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / ".tmp_evaluation",
    )
    args = parser.parse_args()

    results = []

    mt329_chronos = load_frame(args.input_dir, "chronos_final_test_forecasts.csv")
    mt329_seasonal = load_frame(args.input_dir, "seasonal_naive_final_predictions.csv")
    mt329_gb = load_frame(args.input_dir, "gradient_boosting_final_predictions.csv")
    mt329_ridge = load_frame(args.input_dir, "ridge_adapter_final_predictions.csv")
    mt329_bias = load_frame(args.input_dir, "horizon_bias_final_predictions.csv")

    mt329_baselines = mt329_seasonal.merge(
        mt329_gb[["timestamp", "prediction"]],
        on="timestamp",
        suffixes=("_seasonal", "_gb"),
    )
    mt329_baselines = mt329_baselines.rename(columns={
        "prediction_seasonal": "seasonal_naive_prediction",
        "prediction_gb": "gradient_boosting_prediction",
    })
    add_results(
        results,
        "MT_329",
        mt329_chronos,
        mt329_baselines,
        mt329_ridge,
        mt329_bias,
    )

    chronos = load_frame(args.input_dir, "chronos_remaining_clients_final_predictions.csv")
    baselines = load_frame(args.input_dir, "baselines_remaining_clients_final_predictions.csv")
    ridge = load_frame(args.input_dir, "ridge_adapter_remaining_clients_final_predictions.csv")
    bias = load_frame(args.input_dir, "horizon_bias_remaining_clients_final_predictions.csv")

    for client in CLIENTS[1:]:
        add_results(
            results,
            client,
            chronos[chronos["client"] == client].copy(),
            baselines[baselines["client"] == client].copy(),
            ridge[ridge["client"] == client].copy(),
            bias[bias["client"] == client].copy(),
        )

    recalculated = pd.DataFrame(results).sort_values(["client", "model"]).reset_index(drop=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    recalculated.to_csv(
        args.output_dir / "independently_recalculated_final_metrics.csv",
        index=False,
    )
    print(recalculated.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"\nSaved to: {args.output_dir / 'independently_recalculated_final_metrics.csv'}")


if __name__ == "__main__":
    main()
