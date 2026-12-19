
import time
import numpy as np
import pandas as pd
import torch

from chronos import Chronos2Pipeline

# --------------------------------------------------
# 1. Load the hourly electricity dataset
# --------------------------------------------------

file_path = "data/processed/MT_329_hourly.csv"

df = pd.read_csv(file_path)
df["timestamp"] = pd.to_datetime(df["Unnamed: 0"])
df = df[["timestamp", "consumption"]]
df = df.sort_values("timestamp").reset_index(drop=True)

values = df["consumption"].to_numpy(dtype=np.float32)
timestamps = df["timestamp"]

print("Dataset loaded:", len(df), "observations")

# --------------------------------------------------
# 2. Define the experiment
# --------------------------------------------------

split_index = int(len(df) * 0.8)

prediction_length = 24
context_length = 24 * 28
number_of_training_windows = 28
number_of_test_windows = 30

# Start 28 days before the test period.
first_origin = split_index - (
    number_of_training_windows * prediction_length
)

total_windows = (
    number_of_training_windows + number_of_test_windows
)

print("Training/test split:", timestamps.iloc[split_index])
print("Historical residual windows:", number_of_training_windows)
print("Test windows:", number_of_test_windows)
print("Total Chronos forecasts:", total_windows)

# --------------------------------------------------
# 3. Load Chronos-2
# --------------------------------------------------

print("\nLoading Chronos-2...")

pipeline = Chronos2Pipeline.from_pretrained(
    "amazon/chronos-2",
    device_map="cpu"
)

print("Chronos-2 loaded successfully.")

# --------------------------------------------------
# 4. Generate historical and test forecasts
# --------------------------------------------------

all_forecasts = []

start_time = time.time()

for window in range(total_windows):

    origin = first_origin + window * prediction_length
    forecast_end = origin + prediction_length

    context_start = origin - context_length

    if context_start < 0 or forecast_end > len(df):
        print("Skipping invalid window:", window + 1)
        continue

    context = values[context_start:origin]

    actual = values[origin:forecast_end]

    # Generate the 10th, 50th and 90th percentile forecasts.
    quantiles, mean = pipeline.predict_quantiles(
        inputs=[context],
        prediction_length=prediction_length,
        quantile_levels=[0.1, 0.5, 0.9]
    )

    quantile_array = quantiles[0].numpy()

    median_forecast = quantile_array[0, :, 1]

    # Identify whether this is an adaptation-training
    # window or a held-out test window.
    if window < number_of_training_windows:
        period = "historical"
        period_window = window + 1
    else:
        period = "test"
        period_window = (
            window - number_of_training_windows + 1
        )

    window_df = pd.DataFrame({
        "timestamp": timestamps.iloc[
            origin:forecast_end
        ].to_numpy(),

        "forecast_origin": timestamps.iloc[origin],

        "period": period,

        "window": period_window,

        "horizon": range(1, prediction_length + 1),

        "actual": actual,

        "prediction": median_forecast,

        "residual": actual - median_forecast,

        "lower_10": quantile_array[0, :, 0],

        "upper_90": quantile_array[0, :, 2]
    })

    all_forecasts.append(window_df)

    window_mae = np.mean(
        np.abs(actual - median_forecast)
    )

    print(
        f"{period.capitalize()} window "
        f"{period_window}/{number_of_training_windows if period == 'historical' else number_of_test_windows} "
        f"| MAE: {window_mae:.2f}"
    )

# --------------------------------------------------
# 5. Combine all forecast results
# --------------------------------------------------

results = pd.concat(
    all_forecasts,
    ignore_index=True
)

historical_results = results[
    results["period"] == "historical"
]

test_results = results[
    results["period"] == "test"
]

print("\n===================================")
print("CHRONOS RESIDUAL DATA GENERATION")
print("===================================")

print("Historical observations:", len(historical_results))
print("Test observations:", len(test_results))

print(
    "Historical residual MAE:",
    round(
        np.mean(np.abs(historical_results["residual"])),
        4
    )
)

print(
    "Test Chronos MAE:",
    round(
        np.mean(np.abs(test_results["residual"])),
        4
    )
)

print(
    "Total generation time:",
    round(time.time() - start_time, 2),
    "seconds"
)

# --------------------------------------------------
# 6. Save the results
# --------------------------------------------------

results.to_csv(
    "results/tables/chronos_residual_dataset.csv",
    index=False
)

historical_results.to_csv(
    "results/tables/chronos_historical_residuals.csv",
    index=False
)

test_results.to_csv(
    "results/tables/chronos_test_forecasts_for_adapter.csv",
    index=False
)

print("\nFiles saved successfully!")
