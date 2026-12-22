import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.forecasting.adapters import (
    ResidualBuffer,
    create_residual_records,
    fit_horizon_bias_correction,
    fit_ridge_correction,
)


def load(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    for column in ("timestamp", "forecast_origin"):
        if column in frame:
            frame[column] = pd.to_datetime(frame[column])
    return frame


def set_stored_residuals(records, residuals):
    for record, residual in zip(records, residuals):
        record["residual"] = float(residual)
    return records


def run_mt329_final(input_dir: Path, output_dir: Path):
    historical = load(input_dir / "chronos_historical_residuals.csv")
    development = load(input_dir / "chronos_test_forecasts_for_adapter.csv")
    final = load(input_dir / "chronos_final_test_forecasts.csv").sort_values(
        ["window", "horizon"]
    ).reset_index(drop=True)

    buffer = ResidualBuffer(max_records=672)
    buffer.add_completed(set_stored_residuals(
        create_residual_records(
            historical["actual"].to_numpy(),
            historical["lower_10"].to_numpy(),
            historical["prediction"].to_numpy(),
            historical["upper_90"].to_numpy(),
            historical["timestamp"].to_numpy(),
        ),
        historical["residual"].to_numpy(),
    ))
    buffer.add_completed(set_stored_residuals(
        create_residual_records(
            development["actual"].to_numpy(),
            development["lower_10"].to_numpy(),
            development["prediction"].to_numpy(),
            development["upper_90"].to_numpy(),
            development["timestamp"].to_numpy(),
        ),
        development["residual"].to_numpy(),
    ))

    ridge_rows = []
    bias_rows = []

    for window in sorted(final["window"].unique()):
        current = final[final["window"] == window].sort_values(
            "horizon"
        ).reset_index(drop=True)
        if len(current) != 24:
            raise ValueError(f"Window {window}: expected 24 rows")

        training = buffer.snapshot()
        if len(training) != 672:
            raise ValueError(f"Window {window}: expected 672 residual records")

        current_records = set_stored_residuals(
            create_residual_records(
                current["actual"].to_numpy(),
                current["lower_10"].to_numpy(),
                current["prediction"].to_numpy(),
                current["upper_90"].to_numpy(),
                current["timestamp"].to_numpy(),
            ),
            current["residual"].to_numpy(),
        )

        ridge_correction = fit_ridge_correction(
            training,
            [record["features"] for record in current_records],
        )
        ridge_frame = current.copy()
        ridge_frame["estimated_residual"] = ridge_correction
        ridge_frame["corrected_prediction"] = (
            ridge_frame["prediction"].to_numpy() + ridge_correction
        )
        ridge_rows.append(ridge_frame)

        horizon_bias = fit_horizon_bias_correction(training)
        bias_correction = horizon_bias.reindex(current["horizon"]).to_numpy()
        bias_frame = current.copy()
        bias_frame["estimated_residual"] = bias_correction
        bias_frame["corrected_prediction"] = (
            bias_frame["prediction"].to_numpy() + bias_correction
        )
        bias_rows.append(bias_frame)

        buffer.add_completed(current_records)

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(ridge_rows, ignore_index=True).to_csv(
        output_dir / "canonical_ridge_adapter_MT_329_final_predictions.csv",
        index=False,
    )
    pd.concat(bias_rows, ignore_index=True).to_csv(
        output_dir / "canonical_horizon_bias_adapter_MT_329_final_predictions.csv",
        index=False,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "results" / "tables")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / ".tmp_adapters")
    args = parser.parse_args()
    run_mt329_final(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
