
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# --------------------------------------------------
# 1. Paths and settings
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "config" / "selected_clients.json"
DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results" / "tables"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Load configuration
# --------------------------------------------------

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = json.load(file)

clients = config["clients"]
prediction_length = config["prediction_length"]
training_split = config["training_split"]
development_windows = config["development_windows"]

minimum_history = 168

print("Clients:", clients)
print("Forecast horizon:", prediction_length)
print("Development windows:", development_windows)


# --------------------------------------------------
# 3. Feature creation
# --------------------------------------------------

def create_features(values, timestamps, origin, horizon):
    """
    Create features using only observations available
    before the forecast origin.
    """

    history = values[:origin]

    target_timestamp = pd.Timestamp(
        timestamps.iloc[origin + horizon - 1]
    )

    features = [
        history[-1],                   # Lag 1
        history[-24],                  # Lag 24
        history[-48],                  # Lag 48
        history[-168],                 # Lag 168
        np.mean(history[-24:]),        # Mean 24
        np.mean(history[-168:]),       # Mean 168
        np.std(history[-168:]),       # Std 168
        target_timestamp.hour,
        target_timestamp.day_of_week,
        horizon
    ]

    return features


# --------------------------------------------------
# 4. Train 24 horizon-specific models
# --------------------------------------------------

def train_gradient_boosting(values, timestamps, split_index):

    models = {}

    training_origins = range(
        minimum_history,
        split_index - prediction_length + 1
    )

    for horizon in range(1, prediction_length + 1):

        X_train = []
        y_train = []

        for origin in training_origins:

            features = create_features(
                values,
                timestamps,
                origin,
                horizon
            )

            target = values[origin + horizon - 1]

            X_train.append(features)
            y_train.append(target)

        model = HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.08,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=42
        )

        model.fit(
            np.asarray(X_train),
            np.asarray(y_train)
        )

        models[horizon] = model

    return models


# --------------------------------------------------
# 5. Evaluate all clients
# --------------------------------------------------

all_metrics = []
all_predictions = []

for client in clients:

    print("\n" + "=" * 55)
    print(f"Evaluating {client}")
    print("=" * 55)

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
            f"{client}: expected one consumption column."
        )

    values = df[value_columns[0]].astype(float).to_numpy()
    timestamps = df["timestamp"]

    if not np.isfinite(values).all():
        raise ValueError(f"{client}: invalid values found.")

    split_index = int(len(values) * training_split)

    # Train Gradient Boosting using training data only.
    print("Training Gradient Boosting models...")

    models = train_gradient_boosting(
        values,
        timestamps,
        split_index
    )

    seasonal_predictions = []
    gradient_predictions = []

    # --------------------------------------------------
    # 6. Generate development forecasts
    # --------------------------------------------------

    for window in range(development_windows):

        forecast_start = (
            split_index + window * prediction_length
        )

        forecast_end = forecast_start + prediction_length

        if forecast_end > len(values):
            raise ValueError(
                f"{client}: development window exceeds dataset."
            )

        actual = values[forecast_start:forecast_end]

        # Seasonal Naive: repeat the previous 24 hours.
        seasonal_forecast = values[
            forecast_start - prediction_length:forecast_start
        ]

        seasonal_predictions.extend(seasonal_forecast)

        # Gradient Boosting: one model per horizon.
        gb_forecast = []

        for horizon in range(1, prediction_length + 1):

            features = create_features(
                values,
                timestamps,
                forecast_start,
                horizon
            )

            prediction = models[horizon].predict(
                np.asarray([features])
            )[0]

            gb_forecast.append(prediction)

        gradient_predictions.extend(gb_forecast)

        print(
            f"Completed window {window + 1}/{development_windows}",
            end="\r"
        )

    # --------------------------------------------------
    # 7. Calculate metrics and save predictions
    # --------------------------------------------------

    total_observations = development_windows * prediction_length

    if len(seasonal_predictions) != total_observations:
        raise ValueError(f"{client}: incorrect Seasonal Naive length.")

    if len(gradient_predictions) != total_observations:
        raise ValueError(f"{client}: incorrect Gradient Boosting length.")

    development_actual = values[
        split_index:split_index + total_observations
    ]

    development_timestamps = timestamps.iloc[
        split_index:split_index + total_observations
    ].to_numpy()

    predictions_df = pd.DataFrame({
        "client": client,
        "timestamp": development_timestamps,
        "actual": development_actual,
        "seasonal_naive": seasonal_predictions,
        "gradient_boosting": gradient_predictions
    })

    for model_name, prediction_column in [
        ("Seasonal Naive", "seasonal_naive"),
        ("Gradient Boosting", "gradient_boosting")
    ]:

        mae = mean_absolute_error(
            predictions_df["actual"],
            predictions_df[prediction_column]
        )

        rmse = np.sqrt(
            mean_squared_error(
                predictions_df["actual"],
                predictions_df[prediction_column]
            )
        )

        all_metrics.append({
            "client": client,
            "model": model_name,
            "development_windows": development_windows,
            "observations": total_observations,
            "MAE": mae,
            "RMSE": rmse
        })

        print(f"\n{model_name}")
        print(f"MAE:  {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")

    all_predictions.append(predictions_df)

    predictions_path = (
        RESULTS_DIR /
        f"baselines_{client}_development_predictions.csv"
    )

    predictions_df.to_csv(predictions_path, index=False)

    print(f"\nSaved: {predictions_path.name}")


# --------------------------------------------------
# 8. Save combined results
# --------------------------------------------------

combined_metrics = pd.DataFrame(all_metrics)

combined_predictions = pd.concat(
    all_predictions,
    ignore_index=True
)

metrics_path = (
    RESULTS_DIR / "baselines_all_clients_development_metrics.csv"
)

predictions_path = (
    RESULTS_DIR / "baselines_all_clients_development_predictions.csv"
)

combined_metrics.to_csv(metrics_path, index=False)
combined_predictions.to_csv(predictions_path, index=False)

print("\n" + "=" * 55)
print("ALL BASELINE EXPERIMENTS COMPLETED")
print("=" * 55)

print(combined_metrics.to_string(index=False))

print("\nMetrics saved to:", metrics_path)
print("Predictions saved to:", predictions_path)
