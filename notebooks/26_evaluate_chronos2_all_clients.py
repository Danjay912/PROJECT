
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from chronos import Chronos2Pipeline


# --------------------------------------------------
# 1. Project paths and experiment settings
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "config" / "selected_clients.json"
DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results" / "tables"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# These two clients already have development results.
COMPLETED_CLIENTS = ["MT_329", "MT_283"]


# --------------------------------------------------
# 2. Load experiment configuration
# --------------------------------------------------

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = json.load(file)

all_clients = config["clients"]

clients_to_evaluate = [
    client for client in all_clients
    if client not in COMPLETED_CLIENTS
]

prediction_length = config["prediction_length"]
training_split = config["training_split"]
development_windows = config["development_windows"]
context_length = config["chronos_context_hours"]

print("Clients to evaluate:", clients_to_evaluate)
print("Forecast horizon:", prediction_length)
print("Context length:", context_length)
print("Development windows:", development_windows)


# --------------------------------------------------
# 3. Load Chronos-2 once
# --------------------------------------------------

print("\nLoading Chronos-2...")

start_time = time.time()

pipeline = Chronos2Pipeline.from_pretrained(
    "amazon/chronos-2",
    device_map="cpu"
)

print(f"Model loaded in {time.time() - start_time:.2f} seconds.")


# --------------------------------------------------
# 4. Evaluate each remaining client
# --------------------------------------------------

all_metrics = []
all_predictions = []

for client in clients_to_evaluate:

    print("\n" + "=" * 55)
    print(f"Evaluating {client}")
    print("=" * 55)

    input_path = DATA_DIR / f"{client}_hourly.csv"

    if not input_path.exists():
        raise FileNotFoundError(f"Missing data file: {input_path}")

    df = pd.read_csv(input_path)

    if "timestamp" not in df.columns:
        raise ValueError(f"{client}: timestamp column not found.")

    value_columns = [
        column for column in df.columns
        if column != "timestamp"
    ]

    if len(value_columns) != 1:
        raise ValueError(
            f"{client}: expected one consumption column, "
            f"but found {value_columns}"
        )

    value_column = value_columns[0]

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    values = df[value_column].astype(float).to_numpy()

    if not np.isfinite(values).all():
        raise ValueError(f"{client}: data contains invalid values.")

    # Same chronological split used in previous experiments.
    split_index = int(len(values) * training_split)

    expected_windows = development_windows
    expected_observations = expected_windows * prediction_length

    predictions = []

    # Each forecast uses only observations available before
    # the forecast starts.
    for window in range(development_windows):

        forecast_start = split_index + window * prediction_length
        forecast_end = forecast_start + prediction_length

        if forecast_end > len(values):
            raise ValueError(
                f"{client}: development window exceeds dataset."
            )

        context_start = max(0, forecast_start - context_length)

        context = values[context_start:forecast_start]
        actual = values[forecast_start:forecast_end]

        if len(context) != context_length:
            raise ValueError(
                f"{client}: incorrect context length in window {window + 1}."
            )

        quantiles, mean = pipeline.predict_quantiles(
            inputs=[context],
            prediction_length=prediction_length,
            quantile_levels=[0.1, 0.5, 0.9]
        )

        forecast_array = quantiles[0].numpy()

        q10 = forecast_array[0, :, 0]
        q50 = forecast_array[0, :, 1]
        q90 = forecast_array[0, :, 2]

        timestamps = df["timestamp"].iloc[
            forecast_start:forecast_end
        ].to_numpy()

        for i in range(prediction_length):
            predictions.append({
                "client": client,
                "window": window + 1,
                "timestamp": timestamps[i],
                "actual": actual[i],
                "prediction": q50[i],
                "q10": q10[i],
                "q90": q90[i]
            })

        print(
            f"Completed window {window + 1}/{development_windows}",
            end="\r"
        )

    # Convert forecasts to a DataFrame.
    predictions_df = pd.DataFrame(predictions)

    if len(predictions_df) != expected_observations:
        raise ValueError(
            f"{client}: expected {expected_observations} predictions, "
            f"got {len(predictions_df)}."
        )

    # Calculate evaluation metrics.
    mae = mean_absolute_error(
        predictions_df["actual"],
        predictions_df["prediction"]
    )

    rmse = np.sqrt(
        mean_squared_error(
            predictions_df["actual"],
            predictions_df["prediction"]
        )
    )

    metrics = {
        "client": client,
        "development_windows": development_windows,
        "observations": len(predictions_df),
        "context_hours": context_length,
        "prediction_hours": prediction_length,
        "MAE": mae,
        "RMSE": rmse
    }

    all_metrics.append(metrics)
    all_predictions.append(predictions_df)

    # Save this client's predictions.
    predictions_path = (
        RESULTS_DIR /
        f"chronos2_{client}_development_predictions.csv"
    )

    predictions_df.to_csv(predictions_path, index=False)

    # Save this client's metrics.
    metrics_path = (
        RESULTS_DIR /
        f"chronos2_{client}_development_metrics.csv"
    )

    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)

    print(f"\n{client} completed.")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"Saved: {predictions_path.name}")


# --------------------------------------------------
# 5. Save combined results
# --------------------------------------------------

combined_metrics = pd.DataFrame(all_metrics)
combined_predictions = pd.concat(
    all_predictions,
    ignore_index=True
)

metrics_output = (
    RESULTS_DIR / "chronos2_remaining_clients_development_metrics.csv"
)

predictions_output = (
    RESULTS_DIR / "chronos2_remaining_clients_development_predictions.csv"
)

combined_metrics.to_csv(metrics_output, index=False)
combined_predictions.to_csv(predictions_output, index=False)

print("\n" + "=" * 55)
print("ALL REMAINING CLIENTS COMPLETED")
print("=" * 55)

print(combined_metrics.to_string(index=False))

print("\nCombined metrics saved to:", metrics_output)
print("Combined predictions saved to:", predictions_output)
