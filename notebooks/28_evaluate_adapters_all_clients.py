
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from chronos import Chronos2Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# 1. Paths and experiment settings
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "config" / "selected_clients.json"
DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results" / "tables"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = json.load(file)

clients = config["clients"]

prediction_length = config["prediction_length"]
training_split = config["training_split"]
development_windows = config["development_windows"]
context_length = config["chronos_context_hours"]

residual_history_length = 672
ridge_alpha = 10

print("Clients:", clients)
print("Forecast horizon:", prediction_length)
print("Context length:", context_length)
print("Residual history:", residual_history_length)


# --------------------------------------------------
# 2. Feature creation
# --------------------------------------------------

def create_features(prediction, q10, q90, timestamp, horizon):

    hour = timestamp.hour
    weekday = timestamp.day_of_week

    return [
        prediction,
        q90 - q10,
        horizon,
        np.sin(2 * np.pi * hour / 24),
        np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * weekday / 7),
        np.cos(2 * np.pi * weekday / 7)
    ]


# --------------------------------------------------
# 3. Generate one Chronos-2 forecast
# --------------------------------------------------

def generate_forecast(pipeline, context, prediction_length):

    quantiles, mean = pipeline.predict_quantiles(
        inputs=[context],
        prediction_length=prediction_length,
        quantile_levels=[0.1, 0.5, 0.9]
    )

    forecast_array = quantiles[0].numpy()

    return (
        forecast_array[0, :, 0],
        forecast_array[0, :, 1],
        forecast_array[0, :, 2]
    )


# --------------------------------------------------
# 4. Create residual training records
# --------------------------------------------------

def create_residual_records(
    actual,
    q10,
    q50,
    q90,
    timestamps
):

    records = []

    for i in range(len(actual)):

        timestamp = pd.Timestamp(timestamps[i])
        horizon = i + 1

        features = create_features(
            q50[i],
            q10[i],
            q90[i],
            timestamp,
            horizon
        )

        residual = actual[i] - q50[i]

        records.append({
            "features": features,
            "residual": residual,
            "horizon": horizon
        })

    return records


# --------------------------------------------------
# 5. Evaluate one client
# --------------------------------------------------

def evaluate_client(pipeline, client):

    print("\n" + "=" * 60)
    print(f"Evaluating {client}")
    print("=" * 60)

    input_path = DATA_DIR / f"{client}_hourly.csv"

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    df = pd.read_csv(input_path)

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    value_columns = [
        column for column in df.columns
        if column != "timestamp"
    ]

    if len(value_columns) != 1:
        raise ValueError(
            f"{client}: expected exactly one consumption column."
        )

    values = df[value_columns[0]].astype(float).to_numpy()
    timestamps = df["timestamp"]

    if not np.isfinite(values).all():
        raise ValueError(f"{client}: invalid data found.")

    split_index = int(len(values) * training_split)

    historical_start = (
        split_index - residual_history_length
    )

    if historical_start - context_length < 0:
        raise ValueError(
            f"{client}: insufficient history for adapter training."
        )

    # --------------------------------------------------
    # 5A. Generate the initial 28 days of residuals
    # --------------------------------------------------

    print("Generating initial historical residuals...")

    residual_buffer = []

    historical_windows = (
        residual_history_length // prediction_length
    )

    for window in range(historical_windows):

        forecast_start = (
            historical_start + window * prediction_length
        )

        forecast_end = forecast_start + prediction_length

        context = values[
            forecast_start - context_length:forecast_start
        ]

        actual = values[forecast_start:forecast_end]

        q10, q50, q90 = generate_forecast(
            pipeline,
            context,
            prediction_length
        )

        target_timestamps = timestamps.iloc[
            forecast_start:forecast_end
        ].to_numpy()

        records = create_residual_records(
            actual,
            q10,
            q50,
            q90,
            target_timestamps
        )

        residual_buffer.extend(records)

        print(
            f"Historical window {window + 1}/{historical_windows}",
            end="\r"
        )

    if len(residual_buffer) != residual_history_length:
        raise ValueError(
            f"{client}: incorrect initial residual count."
        )

    print("\nInitial residual history ready.")

    # --------------------------------------------------
    # 5B. Generate development forecasts and adapt
    # --------------------------------------------------

    all_predictions = []

    for window in range(development_windows):

        forecast_start = (
            split_index + window * prediction_length
        )

        forecast_end = forecast_start + prediction_length

        if forecast_end > len(values):
            raise ValueError(
                f"{client}: development window exceeds dataset."
            )

        context = values[
            forecast_start - context_length:forecast_start
        ]

        actual = values[forecast_start:forecast_end]

        q10, q50, q90 = generate_forecast(
            pipeline,
            context,
            prediction_length
        )

        target_timestamps = timestamps.iloc[
            forecast_start:forecast_end
        ].to_numpy()

        # Build feature matrix for the current forecast.
        X_current = []

        for i in range(prediction_length):

            timestamp = pd.Timestamp(target_timestamps[i])

            X_current.append(
                create_features(
                    q50[i],
                    q10[i],
                    q90[i],
                    timestamp,
                    i + 1
                )
            )

        X_current = np.asarray(X_current)

        # Use only the latest 672 completed residuals.
        training_records = residual_buffer[
            -residual_history_length:
        ]

        X_train = np.asarray([
            record["features"]
            for record in training_records
        ])

        y_train = np.asarray([
            record["residual"]
            for record in training_records
        ])

        # Ridge residual adapter.
        ridge_model = make_pipeline(
            StandardScaler(),
            Ridge(alpha=ridge_alpha)
        )

        ridge_model.fit(X_train, y_train)

        corrections = ridge_model.predict(X_current)

        ridge_forecast = q50 + corrections

        # Horizon-specific average residual correction.
        residual_df = pd.DataFrame(training_records)

        horizon_corrections = (
            residual_df.groupby("horizon")["residual"].mean()
        )

        bias_corrections = np.asarray([
            horizon_corrections.get(i + 1, y_train.mean())
            for i in range(prediction_length)
        ])

        horizon_bias_forecast = q50 + bias_corrections

        # Save current forecast results.
        for i in range(prediction_length):

            all_predictions.append({
                "client": client,
                "window": window + 1,
                "timestamp": target_timestamps[i],
                "horizon": i + 1,
                "actual": actual[i],
                "chronos_prediction": q50[i],
                "ridge_prediction": ridge_forecast[i],
                "horizon_bias_prediction": horizon_bias_forecast[i],
                "q10": q10[i],
                "q90": q90[i]
            })

        # Only after the current forecast has been evaluated
        # do its actual values become available for adaptation.
        new_records = create_residual_records(
            actual,
            q10,
            q50,
            q90,
            target_timestamps
        )

        residual_buffer.extend(new_records)

        # Keep only the most recent 672 completed residuals.
        residual_buffer = residual_buffer[
            -residual_history_length:
        ]

        print(
            f"Development window {window + 1}/{development_windows}",
            end="\r"
        )

    # --------------------------------------------------
    # 5C. Calculate metrics
    # --------------------------------------------------

    predictions_df = pd.DataFrame(all_predictions)

    expected_observations = (
        development_windows * prediction_length
    )

    if len(predictions_df) != expected_observations:
        raise ValueError(
            f"{client}: expected {expected_observations} predictions, "
            f"got {len(predictions_df)}."
        )

    metrics = []

    model_columns = {
        "Frozen Chronos-2": "chronos_prediction",
        "Ridge Adapter": "ridge_prediction",
        "Horizon Bias Adapter": "horizon_bias_prediction"
    }

    for model_name, column in model_columns.items():

        mae = mean_absolute_error(
            predictions_df["actual"],
            predictions_df[column]
        )

        rmse = np.sqrt(
            mean_squared_error(
                predictions_df["actual"],
                predictions_df[column]
            )
        )

        metrics.append({
            "client": client,
            "model": model_name,
            "development_windows": development_windows,
            "observations": len(predictions_df),
            "MAE": mae,
            "RMSE": rmse
        })

        print(f"\n{model_name}")
        print(f"MAE:  {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")

    # Save individual client results.
    predictions_path = (
        RESULTS_DIR /
        f"adapters_{client}_development_predictions.csv"
    )

    metrics_path = (
        RESULTS_DIR /
        f"adapters_{client}_development_metrics.csv"
    )

    predictions_df.to_csv(predictions_path, index=False)
    pd.DataFrame(metrics).to_csv(metrics_path, index=False)

    print(f"\nSaved: {predictions_path.name}")

    return predictions_df, metrics


# --------------------------------------------------
# 6. Load Chronos-2 once
# --------------------------------------------------

print("\nLoading Chronos-2...")

start_time = time.time()

pipeline = Chronos2Pipeline.from_pretrained(
    "amazon/chronos-2",
    device_map="cpu"
)

print(
    f"Model loaded in {time.time() - start_time:.2f} seconds."
)


# --------------------------------------------------
# 7. Run all six clients
# --------------------------------------------------

all_metrics = []
all_predictions = []

for client in clients:

    predictions_df, metrics = evaluate_client(
        pipeline,
        client
    )

    all_predictions.append(predictions_df)
    all_metrics.extend(metrics)


# --------------------------------------------------
# 8. Save combined results
# --------------------------------------------------

combined_metrics = pd.DataFrame(all_metrics)

combined_predictions = pd.concat(
    all_predictions,
    ignore_index=True
)

metrics_output = (
    RESULTS_DIR / "adapters_all_clients_development_metrics.csv"
)

predictions_output = (
    RESULTS_DIR / "adapters_all_clients_development_predictions.csv"
)

combined_metrics.to_csv(metrics_output, index=False)
combined_predictions.to_csv(predictions_output, index=False)

print("\n" + "=" * 60)
print("ALL ADAPTER EXPERIMENTS COMPLETED")
print("=" * 60)

print(combined_metrics.to_string(index=False))

print("\nMetrics saved to:", metrics_output)
print("Predictions saved to:", predictions_output)
