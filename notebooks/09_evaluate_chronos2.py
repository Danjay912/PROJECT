
import time
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error
from chronos import Chronos2Pipeline


# -----------------------------------------
# 1. Load the hourly electricity dataset
# -----------------------------------------

file_path = "data/processed/MT_329_hourly.csv"

df = pd.read_csv(file_path)

df["timestamp"] = pd.to_datetime(df["Unnamed: 0"])
df = df[["timestamp", "consumption"]]

df = df.sort_values("timestamp").reset_index(drop=True)

values = df["consumption"].to_numpy(dtype=np.float32)

print("Dataset loaded:", len(df), "observations")
print("Date range:", df["timestamp"].min(), "to", df["timestamp"].max())


# -----------------------------------------
# 2. Create chronological train/test split
# -----------------------------------------

split_index = int(len(df) * 0.8)

train = df.iloc[:split_index]
test = df.iloc[split_index:]

print("\nTraining observations:", len(train))
print("Testing observations:", len(test))
print("Test period starts:", test["timestamp"].iloc[0])


# -----------------------------------------
# 3. Configure the experiment
# -----------------------------------------

context_length = 24 * 28  # Four weeks
prediction_length = 24   # Next 24 hours
number_of_windows = 3

quantile_levels = [0.1, 0.5, 0.9]

all_predictions = []

print("\nExperiment configuration:")
print("Context:", context_length, "hours")
print("Forecast horizon:", prediction_length, "hours")
print("Forecast windows:", number_of_windows)


# -----------------------------------------
# 4. Load Chronos-2
# -----------------------------------------

print("\nLoading Chronos-2...")

start_time = time.time()

pipeline = Chronos2Pipeline.from_pretrained(
    "amazon/chronos-2",
    device_map="cpu"
)

print("Model loaded in", round(time.time() - start_time, 2), "seconds")


# -----------------------------------------
# 5. Generate rolling forecasts
# -----------------------------------------

print("\nGenerating forecasts...")

for window in range(number_of_windows):

    # Each window starts 24 hours after the previous one
    origin = split_index + window * prediction_length

    context_start = origin - context_length
    forecast_end = origin + prediction_length

    if context_start < 0 or forecast_end > len(df):
        print("Skipping window", window + 1, "- insufficient data")
        continue

    # Only use observations available before the forecast origin
    context = values[context_start:origin]

    # Actual values for the next 24 hours
    actual = values[origin:forecast_end]

    print(
        f"\nForecast window {window + 1}/{number_of_windows}"
    )
    print("Forecast origin:", df["timestamp"].iloc[origin])

    start_time = time.time()

    quantiles, mean = pipeline.predict_quantiles(
        inputs=[context],
        prediction_length=prediction_length,
        quantile_levels=quantile_levels
    )

    forecast_time = time.time() - start_time

    # Shape: (1, 24, 3)
    forecast_array = quantiles[0].numpy()

    if forecast_array.shape != (1, prediction_length, 3):
        raise ValueError(
            f"Unexpected forecast shape: {forecast_array.shape}"
        )

    median_prediction = forecast_array[0, :, 1]

    # Save actual and predicted values
    window_df = pd.DataFrame({
        "timestamp": df["timestamp"].iloc[origin:forecast_end].to_numpy(),
        "actual": actual,
        "prediction": median_prediction,
        "lower_10": forecast_array[0, :, 0],
        "upper_90": forecast_array[0, :, 2],
        "window": window + 1
    })

    all_predictions.append(window_df)

    window_mae = mean_absolute_error(actual, median_prediction)
    window_rmse = np.sqrt(
        mean_squared_error(actual, median_prediction)
    )

    print("MAE:", round(window_mae, 2))
    print("RMSE:", round(window_rmse, 2))
    print("Forecast time:", round(forecast_time, 2), "seconds")


# -----------------------------------------
# 6. Combine forecasts and calculate metrics
# -----------------------------------------

if not all_predictions:
    raise RuntimeError("No forecasts were generated.")

results = pd.concat(all_predictions, ignore_index=True)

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
print("CHRONOS-2 INITIAL EVALUATION")
print("===================================")

print("Forecasted observations:", len(results))
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))


# -----------------------------------------
# 7. Save predictions and metrics
# -----------------------------------------

results.to_csv(
    "results/tables/chronos2_initial_predictions.csv",
    index=False
)

metrics = pd.DataFrame([{
    "model": "Chronos-2 Frozen",
    "context_hours": context_length,
    "forecast_horizon": prediction_length,
    "forecast_windows": len(all_predictions),
    "observations": len(results),
    "MAE": mae,
    "RMSE": rmse
}])

metrics.to_csv(
    "results/tables/chronos2_initial_metrics.csv",
    index=False
)

print("\nPrediction data saved!")
print("Metrics saved!")
