
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error

# 1. Load the dataset
file_path = "data/processed/MT_329_hourly.csv"

df = pd.read_csv(file_path)
df["timestamp"] = pd.to_datetime(df["Unnamed: 0"])
df = df[["timestamp", "consumption"]]
df = df.sort_values("timestamp").reset_index(drop=True)

values = df["consumption"].to_numpy(dtype=np.float32)

# 2. Evaluation settings
split_index = int(len(df) * 0.8)

prediction_length = 24
number_of_windows = 30

predictions = []

print("Starting fair Seasonal Naive evaluation")

# 3. Generate forecasts
for window in range(number_of_windows):

    origin = split_index + window * prediction_length

    forecast_end = origin + prediction_length

    # Previous 24 actual hours
    context = values[origin - 24:origin]

    # Actual next 24 hours
    actual = values[origin:forecast_end]

    # Seasonal Naive forecast
    forecast = context.copy()

    window_df = pd.DataFrame({
        "timestamp": df["timestamp"].iloc[
            origin:forecast_end
        ].to_numpy(),
        "actual": actual,
        "prediction": forecast,
        "window": window + 1
    })

    predictions.append(window_df)

    mae = mean_absolute_error(actual, forecast)

    rmse = np.sqrt(
        mean_squared_error(actual, forecast)
    )

    print(
        f"Window {window + 1}/{number_of_windows} | "
        f"MAE: {mae:.2f} | RMSE: {rmse:.2f}"
    )

# 4. Combine predictions
results = pd.concat(predictions, ignore_index=True)

# 5. Calculate overall metrics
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
print("FAIR SEASONAL NAIVE EVALUATION")
print("===================================")

print("Forecast windows:", number_of_windows)
print("Forecasted observations:", len(results))
print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))

# 6. Save results
results.to_csv(
    "results/tables/seasonal_naive_fair_predictions.csv",
    index=False
)

metrics = pd.DataFrame([{
    "model": "Seasonal Naive",
    "forecast_windows": number_of_windows,
    "observations": len(results),
    "MAE": mae,
    "RMSE": rmse
}])

metrics.to_csv(
    "results/tables/seasonal_naive_fair_metrics.csv",
    index=False
)

print("\nResults saved successfully!")

