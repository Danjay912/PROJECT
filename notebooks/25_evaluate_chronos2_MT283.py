
import time
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error
from chronos import Chronos2Pipeline

# --------------------------------------------------
# 1. Load MT_283 hourly dataset
# --------------------------------------------------

file_path = "data/processed/MT_283_hourly.csv"

df = pd.read_csv(file_path)

df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df[["timestamp", "consumption"]]
df = df.sort_values("timestamp").reset_index(drop=True)

values = df["consumption"].to_numpy(dtype=np.float32)

print("Dataset loaded:", len(df), "observations")
print("Date range:", df["timestamp"].min(), "to", df["timestamp"].max())

# --------------------------------------------------
# 2. Chronological train/test split
# --------------------------------------------------

split_index = int(len(df) * 0.8)

print("\nTraining observations:", split_index)
print("Testing observations:", len(df) - split_index)
print("Test period starts:", df["timestamp"].iloc[split_index])

# --------------------------------------------------
# 3. Experiment configuration
# --------------------------------------------------

context_length = 672
prediction_length = 24
number_of_windows = 30
quantile_levels = [0.1, 0.5, 0.9]

all_predictions = []

print("\nExperiment configuration:")
print("Client: MT_283")
print("Context:", context_length, "hours")
print("Forecast horizon:", prediction_length, "hours")
print("Forecast windows:", number_of_windows)

# --------------------------------------------------
# 4. Load Chronos-2
# --------------------------------------------------

print("\nLoading Chronos-2...")

start_time = time.time()

pipeline = Chronos2Pipeline.from_pretrained(
    "amazon/chronos-2",
    device_map="cpu"
)

print("Model loaded in", round(time.time() - start_time, 2), "seconds")

# --------------------------------------------------
# 5. Generate development forecasts
# --------------------------------------------------

print("\nGenerating development forecasts...")

for window in range(number_of_windows):

    origin = split_index + window * prediction_length

    context_start = origin - context_length
    forecast_end = origin + prediction_length

    if context_start < 0 or forecast_end > len(df):
        raise ValueError(f"Insufficient data for window {window + 1}")

    context = values[context_start:origin]
    actual = values[origin:forecast_end]

    print(f"\nForecast window {window + 1}/{number_of_windows}")
    print("Forecast origin:", df["timestamp"].iloc[origin])

    start_time = time.time()

    quantiles, mean = pipeline.predict_quantiles(
        inputs=[context],
        prediction_length=prediction_length,
        quantile_levels=quantile_levels
    )

    forecast_time = time.time() - start_time

    forecast_array = quantiles[0].numpy()

    if forecast_array.shape != (1, prediction_length, 3):
        raise ValueError(
            f"Unexpected forecast shape: {forecast_array.shape}"
        )

    median_prediction = forecast_array[0, :, 1]

    window_df = pd.DataFrame({
        "timestamp": df["timestamp"].iloc[
            origin:forecast_end
        ].to_numpy(),
        "forecast_origin": df["timestamp"].iloc[origin],
        "period": "development",
        "window": window + 1,
        "horizon": np.arange(1, prediction_length + 1),
        "actual": actual,
        "prediction": median_prediction,
        "residual": actual - median_prediction,
        "lower_10": forecast_array[0, :, 0],
        "upper_90": forecast_array[0, :, 2]
    })

    all_predictions.append(window_df)

    window_mae = mean_absolute_error(actual, median_prediction)

    window_rmse = np.sqrt(
        mean_squared_error(actual, median_prediction)
    )

    print("MAE:", round(window_mae, 2))
    print("RMSE:", round(window_rmse, 2))
    print("Forecast time:", round(forecast_time, 2), "seconds")

# --------------------------------------------------
# 6. Calculate overall metrics
# --------------------------------------------------

if len(all_predictions) != number_of_windows:
    raise RuntimeError("Not all forecast windows were generated.")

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
print("MT_283 CHRONOS-2 DEVELOPMENT RESULTS")
print("===================================")

print("Forecast windows:", results["window"].nunique())
print("Forecasted observations:", len(results))
print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))

# --------------------------------------------------
# 7. Save results
# --------------------------------------------------

results.to_csv(
    "results/tables/chronos2_MT283_development_predictions.csv",
    index=False
)

metrics = pd.DataFrame([{
    "client": "MT_283",
    "model": "Chronos-2 Frozen",
    "context_hours": context_length,
    "forecast_horizon": prediction_length,
    "forecast_windows": results["window"].nunique(),
    "observations": len(results),
    "MAE": mae,
    "RMSE": rmse
}])

metrics.to_csv(
    "results/tables/chronos2_MT283_development_metrics.csv",
    index=False
)

print("\nPrediction data saved!")
print("Metrics saved!")
