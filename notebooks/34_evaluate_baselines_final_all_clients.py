
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================================================
# 1. PROJECT SETTINGS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CONFIG_PATH = PROJECT_ROOT / "config" / "selected_clients.json"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results" / "tables"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = json.load(file)

ALL_CLIENTS = config["clients"]

# MT_329 already has final baseline results.
CLIENTS = [client for client in ALL_CLIENTS if client != "MT_329"]

PREDICTION_LENGTH = config["prediction_length"]
TRAINING_SPLIT = config["training_split"]
DEVELOPMENT_WINDOWS = config["development_windows"]
FINAL_TEST_WINDOWS = config["final_test_windows"]

EXPECTED_OBSERVATIONS = PREDICTION_LENGTH * FINAL_TEST_WINDOWS

print("=" * 65)
print("FINAL TEST: SEASONAL NAIVE AND GRADIENT BOOSTING")
print("=" * 65)

print("Clients:", CLIENTS)
print("Forecast horizon:", PREDICTION_LENGTH)
print("Final-test windows:", FINAL_TEST_WINDOWS)


# ============================================================
# 2. FEATURE GENERATION
# ============================================================

def create_features(values, timestamps, origin, horizon):
    """
    Generate features using observations available before
    the forecast origin.

    origin: index of the first observation to forecast.
    horizon: forecast position, from 1 to 24.
    """

    history = values[:origin]

    if len(history) < 168:
        raise ValueError("At least 168 historical observations required.")

    target_timestamp = timestamps.iloc[origin + horizon - 1]

    features = [
        history[-1],                    # lag 1
        history[-24],                   # lag 24
        history[-48],                   # lag 48
        history[-168],                  # lag 168
        np.mean(history[-24:]),         # mean of last 24 hours
        np.mean(history[-168:]),       # mean of last 168 hours
        np.std(history[-168:]),        # standard deviation
        target_timestamp.hour,
        target_timestamp.dayofweek,
        horizon
    ]

    return features


# ============================================================
# 3. EVALUATE EACH CLIENT
# ============================================================

all_predictions = []
all_metrics = []

reference_timestamps = None

for client in CLIENTS:

    print("\n" + "=" * 65)
    print("Processing:", client)
    print("=" * 65)

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    data_path = DATA_DIR / f"{client}_hourly.csv"

    if not data_path.exists():
        raise FileNotFoundError(data_path)

    df = pd.read_csv(data_path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    if df["timestamp"].duplicated().any():
        raise ValueError(f"Duplicate timestamps in {client}.")

    if df["timestamp"].isna().any():
        raise ValueError(f"Missing timestamps in {client}.")

    if len(df) != 35063:
        raise ValueError(
            f"Unexpected observation count for {client}: {len(df)}"
        )

    values = df["consumption"].to_numpy(dtype=float)
    timestamps = df["timestamp"]

    if not np.isfinite(values).all():
        raise ValueError(f"Invalid values found in {client}.")

    # --------------------------------------------------------
    # Calculate split boundaries
    # --------------------------------------------------------

    split_index = int(len(df) * TRAINING_SPLIT)

    final_start = (
        split_index
        + DEVELOPMENT_WINDOWS * PREDICTION_LENGTH
    )

    final_end = (
        final_start
        + FINAL_TEST_WINDOWS * PREDICTION_LENGTH
    )

    if final_end > len(df):
        raise ValueError(f"Final-test range exceeds data for {client}.")

    test_timestamps = timestamps.iloc[
        final_start:final_end
    ].reset_index(drop=True)

    if reference_timestamps is None:
        reference_timestamps = test_timestamps
    elif not test_timestamps.equals(reference_timestamps):
        raise ValueError(f"Timestamp mismatch for {client}.")

    print("Final-test start:", test_timestamps.iloc[0])
    print("Final-test end:  ", test_timestamps.iloc[-1])

    # --------------------------------------------------------
    # Train Gradient Boosting models
    # --------------------------------------------------------

    print("\nTraining 24 Gradient Boosting models...")

    models = []

    # Training origins use only the original training period.
    training_origins = range(
        168,
        split_index - PREDICTION_LENGTH + 1
    )

    for horizon in range(1, PREDICTION_LENGTH + 1):

        X_train = []
        y_train = []

        for origin in training_origins:

            features = create_features(
                values,
                timestamps,
                origin,
                horizon
            )

            target_index = origin + horizon - 1

            X_train.append(features)
            y_train.append(values[target_index])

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

        models.append(model)

        if horizon % 6 == 0:
            print(f"Trained horizon {horizon}/24")

    # --------------------------------------------------------
    # Generate final-test forecasts
    # --------------------------------------------------------

    print("\nGenerating final-test forecasts...")

    client_predictions = []

    for window in range(FINAL_TEST_WINDOWS):

        origin = final_start + window * PREDICTION_LENGTH

        actual = values[
            origin:origin + PREDICTION_LENGTH
        ]

        if len(actual) != PREDICTION_LENGTH:
            raise ValueError("Incorrect forecast window size.")

        seasonal_prediction = values[
            origin - PREDICTION_LENGTH:origin
        ].copy()

        gb_prediction = []

        for horizon in range(1, PREDICTION_LENGTH + 1):

            features = create_features(
                values,
                timestamps,
                origin,
                horizon
            )

            prediction = models[horizon - 1].predict(
                np.asarray([features])
            )[0]

            gb_prediction.append(float(prediction))

        gb_prediction = np.asarray(gb_prediction)

        forecast_timestamps = timestamps.iloc[
            origin:origin + PREDICTION_LENGTH
        ]

        forecast_origin = timestamps.iloc[origin - 1]

        for h in range(PREDICTION_LENGTH):

            client_predictions.append({
                "client": client,
                "timestamp": forecast_timestamps.iloc[h],
                "forecast_origin": forecast_origin,
                "period": "final_test",
                "window": window + 31,
                "horizon": h + 1,
                "actual": float(actual[h]),
                "seasonal_naive_prediction": float(
                    seasonal_prediction[h]
                ),
                "gradient_boosting_prediction": float(
                    gb_prediction[h]
                )
            })

        print(f"Completed window {window + 31}/60")

    # --------------------------------------------------------
    # Calculate metrics
    # --------------------------------------------------------

    client_df = pd.DataFrame(client_predictions)

    for model_name, prediction_column in [
        ("Seasonal Naive", "seasonal_naive_prediction"),
        ("Gradient Boosting", "gradient_boosting_prediction")
    ]:

        mae = mean_absolute_error(
            client_df["actual"],
            client_df[prediction_column]
        )

        rmse = np.sqrt(
            mean_squared_error(
                client_df["actual"],
                client_df[prediction_column]
            )
        )

        all_metrics.append({
            "client": client,
            "model": model_name,
            "forecast_windows": FINAL_TEST_WINDOWS,
            "observations": len(client_df),
            "MAE": mae,
            "RMSE": rmse
        })

        print(f"\n{model_name}:")
        print(f"MAE:  {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")

    # Save individual client predictions.
    individual_path = (
        RESULTS_DIR / f"baselines_{client}_final_predictions.csv"
    )

    client_df.to_csv(individual_path, index=False)

    all_predictions.append(client_df)

    print("\nSaved:", individual_path)


# ============================================================
# 4. SAVE COMBINED RESULTS
# ============================================================

combined_predictions = pd.concat(
    all_predictions,
    ignore_index=True
)

combined_metrics = pd.DataFrame(all_metrics)

predictions_path = (
    RESULTS_DIR / "baselines_remaining_clients_final_predictions.csv"
)

metrics_path = (
    RESULTS_DIR / "baselines_remaining_clients_final_metrics.csv"
)

combined_predictions.to_csv(predictions_path, index=False)
combined_metrics.to_csv(metrics_path, index=False)


# ============================================================
# 5. VALIDATION
# ============================================================

print("\n" + "=" * 65)
print("FINAL BASELINE RESULTS")
print("=" * 65)

print(combined_metrics.to_string(index=False))

print("\nTotal clients:", combined_predictions["client"].nunique())
print("Total prediction rows:", len(combined_predictions))

assert len(combined_predictions) == (
    len(CLIENTS) * EXPECTED_OBSERVATIONS
)

assert combined_predictions.groupby("client").size().eq(
    EXPECTED_OBSERVATIONS
).all()

assert not combined_predictions.duplicated(
    subset=["client", "timestamp"]
).any()

assert combined_predictions[
    ["actual", "seasonal_naive_prediction",
     "gradient_boosting_prediction"]
].notna().all().all()

print("\nPASS: All five clients have 720 predictions.")
print("PASS: No duplicate client timestamps.")
print("PASS: All prediction values are valid.")
print("PASS: Final-test timestamps are aligned.")

print("\nFinal baseline evaluation completed.")
