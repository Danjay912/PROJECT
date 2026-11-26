
import time
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# --------------------------------------------------
# 1. Load the dataset
# --------------------------------------------------

file_path = "data/processed/MT_329_hourly.csv"

df = pd.read_csv(file_path)
df["timestamp"] = pd.to_datetime(df["Unnamed: 0"])
df = df[["timestamp", "consumption"]]
df = df.sort_values("timestamp").reset_index(drop=True)

values = df["consumption"].to_numpy(dtype=np.float64)
timestamps = df["timestamp"]

print("Dataset loaded:", len(df), "observations")

# --------------------------------------------------
# 2. Define experiment settings
# --------------------------------------------------

split_index = int(len(df) * 0.8)

prediction_length = 24
number_of_windows = 30

# We need 168 previous hours for the longest lag.
minimum_history = 168

print("Training observations:", split_index)
print("Test period starts:", timestamps.iloc[split_index])
print("Forecast windows:", number_of_windows)

# --------------------------------------------------
# 3. Feature extraction
# --------------------------------------------------

def make_features(origin, horizon):
    """
    Build features using observations available at
    the forecast origin only.

    origin: index of the first forecast timestamp
    horizon: forecast step from 1 to 24
    """

    target_index = origin + horizon - 1
    target_time = timestamps.iloc[target_index]

    history_24 = values[origin - 24:origin]
    history_168 = values[origin - 168:origin]

    features = [
        values[origin - 1],          # lag 1
        values[origin - 24],         # lag 24
        values[origin - 48],         # lag 48
        values[origin - 168],        # lag 168
        np.mean(history_24),         # rolling mean 24
        np.mean(history_168),        # rolling mean 168
        np.std(history_24),          # rolling std 24
        target_time.hour,
        target_time.day_of_week,
        horizon
    ]

    return features


# --------------------------------------------------
# 4. Train one model for each forecast horizon
# --------------------------------------------------

print("\nTraining 24 horizon-specific models...")

models = []

training_origins = range(
    minimum_history,
    split_index - prediction_length + 1
)

start_training = time.time()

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
        f"Trained horizon {horizon}/{prediction_length} "
        f"using {len(X_train)} examples"
    )

print(
    "\nTraining completed in",
    round(time.time() - start_training, 2),
    "seconds"
)

# --------------------------------------------------
# 5. Generate forecasts at the shared test origins
# --------------------------------------------------

all_predictions = []

print("\nStarting fair Gradient Boosting evaluation...")

for window in range(number_of_windows):

    origin = split_index + window * prediction_length
    forecast_end = origin + prediction_length

    if forecast_end > len(df):
        print("Skipping window", window + 1)
        continue

    actual = values[origin:forecast_end]
    forecasts = []

    for horizon in range(1, prediction_length + 1):

        X = np.asarray([
            make_features(origin, horizon)
        ])

        prediction = models[horizon - 1].predict(X)[0]
        forecasts.append(prediction)

    forecasts = np.asarray(forecasts)

    window_df = pd.DataFrame({
        "timestamp": timestamps.iloc[
            origin:forecast_end
        ].to_numpy(),
        "actual": actual,
        "prediction": forecasts,
        "window": window + 1
    })

    all_predictions.append(window_df)

    window_mae = mean_absolute_error(actual, forecasts)

    window_rmse = np.sqrt(
        mean_squared_error(actual, forecasts)
    )

    print(
        f"Window {window + 1}/{number_of_windows} | "
        f"MAE: {window_mae:.2f} | "
        f"RMSE: {window_rmse:.2f}"
    )

# --------------------------------------------------
# 6. Calculate overall metrics
# --------------------------------------------------

results = pd.concat(
    all_predictions,
    ignore_index=True
)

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

print("\n===================================")
print("FAIR GRADIENT BOOSTING EVALUATION")
print("===================================")

print("Forecast windows:", results["window"].nunique())
print("Forecasted observations:", len(results))
print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))

# --------------------------------------------------
# 7. Save predictions and metrics
# --------------------------------------------------

results.to_csv(
    "results/tables/gradient_boosting_fair_predictions.csv",
    index=False
)

metrics = pd.DataFrame([{
    "model": "Gradient Boosting",
    "forecast_windows": results["window"].nunique(),
    "observations": len(results),
    "MAE": mae,
    "RMSE": rmse
}])

metrics.to_csv(
    "results/tables/gradient_boosting_fair_metrics.csv",
    index=False
)

print("\nResults saved successfully!")
