
import time
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# --------------------------------------------------
# 1. Load original dataset and Chronos final forecasts
# --------------------------------------------------

df = pd.read_csv("data/processed/MT_329_hourly.csv")

df["timestamp"] = pd.to_datetime(df["Unnamed: 0"])
df = df[["timestamp", "consumption"]]
df = df.sort_values("timestamp").reset_index(drop=True)

chronos = pd.read_csv(
    "results/tables/chronos_final_test_forecasts.csv"
)

chronos["timestamp"] = pd.to_datetime(chronos["timestamp"])
chronos["forecast_origin"] = pd.to_datetime(
    chronos["forecast_origin"]
)

values = df["consumption"].to_numpy(dtype=np.float64)
timestamps = df["timestamp"]

print("Dataset observations:", len(df))
print("Chronos final observations:", len(chronos))

# --------------------------------------------------
# 2. Check the final test period
# --------------------------------------------------

split_index = int(len(df) * 0.8)

prediction_length = 24
minimum_history = 168

# Use the exact forecast windows from Chronos.
chronos = chronos.sort_values(
    ["window", "horizon"]
).reset_index(drop=True)

if len(chronos) != 720:
    raise ValueError(
        f"Expected 720 Chronos observations, found {len(chronos)}"
    )

if chronos["window"].nunique() != 30:
    raise ValueError("Expected exactly 30 forecast windows.")

# Map timestamps to their positions in the original dataset.
timestamp_to_index = {
    timestamp: index
    for index, timestamp in enumerate(timestamps)
}

origins = []

for window in sorted(chronos["window"].unique()):

    window_data = chronos[
        chronos["window"] == window
    ]

    origin_time = window_data["forecast_origin"].iloc[0]

    if origin_time not in timestamp_to_index:
        raise ValueError(
            f"Forecast origin not found: {origin_time}"
        )

    origin = timestamp_to_index[origin_time]
    origins.append(origin)

    # Check that the forecast timestamps are consecutive.
    expected_timestamps = timestamps.iloc[
        origin:origin + prediction_length
    ].reset_index(drop=True)

    actual_timestamps = window_data[
        "timestamp"
    ].reset_index(drop=True)

    if not expected_timestamps.equals(actual_timestamps):
        raise ValueError(
            f"Timestamp mismatch in window {window}"
        )

    # Check that actual values match Chronos' evaluation data.
    expected_actual = values[
        origin:origin + prediction_length
    ]

    if not np.allclose(
        expected_actual,
        window_data["actual"].to_numpy(),
        rtol=1e-5,
        atol=1e-3
    ):
        raise ValueError(
            f"Actual values do not match in window {window}"
        )

print("\nFinal test period verified.")
print("Forecast windows:", len(origins))
print("Observations per window:", prediction_length)
print("First forecast origin:", chronos["forecast_origin"].min())
print("Last forecast timestamp:", chronos["timestamp"].max())

# --------------------------------------------------
# 3. Feature extraction for Gradient Boosting
# --------------------------------------------------

def make_features(origin, horizon):

    target_index = origin + horizon - 1
    target_time = timestamps.iloc[target_index]

    history_24 = values[origin - 24:origin]
    history_168 = values[origin - 168:origin]

    features = [
        values[origin - 1],
        values[origin - 24],
        values[origin - 48],
        values[origin - 168],
        np.mean(history_24),
        np.mean(history_168),
        np.std(history_24),
        target_time.hour,
        target_time.day_of_week,
        horizon
    ]

    return features


# --------------------------------------------------
# 4. Train Gradient Boosting models
# --------------------------------------------------

print("\nTraining 24 Gradient Boosting models...")

models = []

training_origins = range(
    minimum_history,
    split_index - prediction_length + 1
)

start_time = time.time()

for horizon in range(1, prediction_length + 1):

    X_train = []
    y_train = []

    for origin in training_origins:

        target_index = origin + horizon - 1

        X_train.append(
            make_features(origin, horizon)
        )

        y_train.append(
            values[target_index]
        )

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

print(
    "Training completed in",
    round(time.time() - start_time, 2),
    "seconds"
)

# --------------------------------------------------
# 5. Evaluate both baselines on the final windows
# --------------------------------------------------

seasonal_predictions = []
gradient_predictions = []

print("\nEvaluating final test period...")

for window_number, origin in enumerate(origins, start=1):

    forecast_end = origin + prediction_length

    actual = values[origin:forecast_end]

    # Seasonal Naive: repeat the previous 24 actual hours.
    seasonal_forecast = values[origin - 24:origin]

    # Gradient Boosting: use the trained horizon models.
    gradient_forecast = []

    for horizon in range(1, prediction_length + 1):

        features = np.asarray([
            make_features(origin, horizon)
        ])

        prediction = models[horizon - 1].predict(features)[0]

        gradient_forecast.append(prediction)

    gradient_forecast = np.asarray(gradient_forecast)

    window_timestamps = timestamps.iloc[
        origin:forecast_end
    ].to_numpy()

    seasonal_predictions.append(
        pd.DataFrame({
            "timestamp": window_timestamps,
            "actual": actual,
            "prediction": seasonal_forecast,
            "window": window_number
        })
    )

    gradient_predictions.append(
        pd.DataFrame({
            "timestamp": window_timestamps,
            "actual": actual,
            "prediction": gradient_forecast,
            "window": window_number
        })
    )

    seasonal_mae = mean_absolute_error(
        actual, seasonal_forecast
    )

    gradient_mae = mean_absolute_error(
        actual, gradient_forecast
    )

    print(
        f"Window {window_number}/30 | "
        f"Seasonal Naive MAE: {seasonal_mae:.2f} | "
        f"Gradient Boosting MAE: {gradient_mae:.2f}"
    )

# --------------------------------------------------
# 6. Calculate final metrics
# --------------------------------------------------

seasonal_results = pd.concat(
    seasonal_predictions,
    ignore_index=True
)

gradient_results = pd.concat(
    gradient_predictions,
    ignore_index=True
)

def calculate_metrics(results, model_name):

    mae = mean_absolute_error(
        results["actual"],
        results["prediction"]
    )

    rmse = np.sqrt(
        mean_squared_error(
            results["actual"],
            results["prediction"]
        )
    )

    return {
        "model": model_name,
        "forecast_windows": results["window"].nunique(),
        "observations": len(results),
        "MAE": mae,
        "RMSE": rmse
    }


metrics = pd.DataFrame([
    calculate_metrics(
        seasonal_results,
        "Seasonal Naive"
    ),
    calculate_metrics(
        gradient_results,
        "Gradient Boosting"
    )
])

print("\n===================================")
print("FINAL TEST BASELINE COMPARISON")
print("===================================")

print(metrics.to_string(index=False))

# --------------------------------------------------
# 7. Save results
# --------------------------------------------------

seasonal_results.to_csv(
    "results/tables/seasonal_naive_final_predictions.csv",
    index=False
)

gradient_results.to_csv(
    "results/tables/gradient_boosting_final_predictions.csv",
    index=False
)

metrics.to_csv(
    "results/tables/final_baseline_comparison.csv",
    index=False
)

print("\nAll final baseline results saved successfully!")
