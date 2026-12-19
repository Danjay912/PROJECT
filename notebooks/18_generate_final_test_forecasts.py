
import time
import numpy as np
import pandas as pd

from chronos import Chronos2Pipeline

# --------------------------------------------------
# 1. Load data
# --------------------------------------------------

df = pd.read_csv(
    "data/processed/MT_329_hourly.csv"
)

df["timestamp"] = pd.to_datetime(df["Unnamed: 0"])
df = df[["timestamp", "consumption"]]
df = df.sort_values("timestamp").reset_index(drop=True)

values = df["consumption"].to_numpy(dtype=np.float32)
timestamps = df["timestamp"]

# --------------------------------------------------
# 2. Experiment settings
# --------------------------------------------------

split_index = int(len(df) * 0.8)

prediction_length = 24
context_length = 672

# The previous 30 windows are development data.
first_final_window = 30
number_of_final_windows = 30

print("Final evaluation starts at:")
print(timestamps.iloc[
    split_index + first_final_window * 24
])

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
# 4. Generate final forecasts
# --------------------------------------------------

all_forecasts = []

start_time = time.time()

for i in range(number_of_final_windows):

    window = first_final_window + i

    origin = split_index + window * prediction_length
    forecast_end = origin + prediction_length

    context_start = origin - context_length

    context = values[context_start:origin]
    actual = values[origin:forecast_end]

    quantiles, mean = pipeline.predict_quantiles(
        inputs=[context],
        prediction_length=prediction_length,
        quantile_levels=[0.1, 0.5, 0.9]
    )

    quantile_array = quantiles[0].numpy()

    median_forecast = quantile_array[0, :, 1]

    window_df = pd.DataFrame({
        "timestamp": timestamps.iloc[
            origin:forecast_end
        ].to_numpy(),

        "forecast_origin": timestamps.iloc[origin],

        "period": "final_test",

        "window": i + 1,

        "horizon": range(1, prediction_length + 1),

        "actual": actual,

        "prediction": median_forecast,

        "residual": actual - median_forecast,

        "lower_10": quantile_array[0, :, 0],

        "upper_90": quantile_array[0, :, 2]
    })

    all_forecasts.append(window_df)

    mae = np.mean(
        np.abs(actual - median_forecast)
    )

    print(
        f"Final window {i + 1}/{number_of_final_windows} "
        f"| MAE: {mae:.2f}"
    )

# --------------------------------------------------
# 5. Save final test forecasts
# --------------------------------------------------

results = pd.concat(
    all_forecasts,
    ignore_index=True
)

results.to_csv(
    "results/tables/chronos_final_test_forecasts.csv",
    index=False
)

print("\n===================================")
print("FINAL TEST FORECAST GENERATION")
print("===================================")

print("Forecast windows:", results["window"].nunique())
print("Observations:", len(results))

print(
    "Chronos MAE:",
    round(
        np.mean(np.abs(results["residual"])),
        4
    )
)

print(
    "Chronos RMSE:",
    round(
        np.sqrt(np.mean(results["residual"] ** 2)),
        4
    )
)

print(
    "Generation time:",
    round(time.time() - start_time, 2),
    "seconds"
)

print("\nFinal test forecasts saved successfully!")
