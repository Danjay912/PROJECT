
import time
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error
from chronos import Chronos2Pipeline

# 1. Load dataset
file_path = "data/processed/MT_329_hourly.csv"

df = pd.read_csv(file_path)
df["timestamp"] = pd.to_datetime(df["Unnamed: 0"])
df = df[["timestamp", "consumption"]]
df = df.sort_values("timestamp").reset_index(drop=True)

values = df["consumption"].to_numpy(dtype=np.float32)

print("Dataset loaded:", len(df), "observations")

# 2. Define evaluation settings
split_index = int(len(df) * 0.8)

prediction_length = 24
number_of_windows = 30

context_budgets = {
    "1_week": 24 * 7,
    "2_weeks": 24 * 14,
    "4_weeks": 24 * 28
}

quantile_levels = [0.1, 0.5, 0.9]

all_predictions = []
all_metrics = []

# 3. Load Chronos-2 once
print("\nLoading Chronos-2...")

start_time = time.time()

pipeline = Chronos2Pipeline.from_pretrained(
    "amazon/chronos-2",
    device_map="cpu"
)

print("Model loaded in", round(time.time() - start_time, 2), "seconds")

# 4. Evaluate each history budget
for budget_name, context_length in context_budgets.items():

    print("\n===================================")
    print("HISTORY BUDGET:", budget_name)
    print("Context hours:", context_length)
    print("===================================")

    budget_predictions = []

    for window in range(number_of_windows):

        origin = split_index + window * prediction_length

        context_start = origin - context_length
        forecast_end = origin + prediction_length

        if context_start < 0 or forecast_end > len(df):
            print("Skipping window:", window + 1)
            continue

        context = values[context_start:origin]
        actual = values[origin:forecast_end]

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
            "actual": actual,
            "prediction": median_prediction,
            "lower_10": forecast_array[0, :, 0],
            "upper_90": forecast_array[0, :, 2],
            "history_budget": budget_name,
            "context_hours": context_length,
            "window": window + 1
        })

        budget_predictions.append(window_df)

        window_mae = mean_absolute_error(
            actual, median_prediction
        )

        window_rmse = np.sqrt(
            mean_squared_error(actual, median_prediction)
        )

        print(
            f"Window {window + 1}/{number_of_windows} | "
            f"MAE: {window_mae:.2f} | "
            f"RMSE: {window_rmse:.2f} | "
            f"Time: {forecast_time:.2f}s"
        )

    # 5. Calculate overall metrics for this budget
    budget_results = pd.concat(
        budget_predictions,
        ignore_index=True
    )

    mae = mean_absolute_error(
        budget_results["actual"],
        budget_results["prediction"]
    )

    rmse = np.sqrt(
        mean_squared_error(
            budget_results["actual"],
            budget_results["prediction"]
        )
    )

    all_predictions.append(budget_results)

    all_metrics.append({
        "model": "Chronos-2 Frozen",
        "history_budget": budget_name,
        "context_hours": context_length,
        "forecast_windows": len(budget_predictions),
        "observations": len(budget_results),
        "MAE": mae,
        "RMSE": rmse
    })

    print("\nOverall MAE:", round(mae, 2))
    print("Overall RMSE:", round(rmse, 2))

# 6. Save results
final_predictions = pd.concat(
    all_predictions,
    ignore_index=True
)

metrics_df = pd.DataFrame(all_metrics)

final_predictions.to_csv(
    "results/tables/chronos2_history_budget_predictions.csv",
    index=False
)

metrics_df.to_csv(
    "results/tables/chronos2_history_budget_metrics.csv",
    index=False
)

print("\n===================================")
print("HISTORY BUDGET EXPERIMENT COMPLETE")
print("===================================")

print(metrics_df.to_string(index=False))

print("\nPrediction results saved!")
print("Metrics saved!")
