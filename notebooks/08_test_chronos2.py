
import pandas as pd
import time
from chronos import Chronos2Pipeline

# ---------------------------------
# 1. Load the electricity dataset
# ---------------------------------

file_path = "data/processed/MT_329_hourly.csv"

df = pd.read_csv(file_path)

print("\nCSV column names:")
print(df.columns.tolist())

print("\nFirst five rows:")
print(df.head())

print("\nCSV information:")
print(df.info())

print("Dataset loaded successfully!")
print(df.head())
print("\nDataset shape:", df.shape)

# ---------------------------------
# 2. Prepare historical observations
# ---------------------------------

# Use the last 4 weeks of hourly readings
context = df["consumption"].tail(24 * 7 * 4)

print("\nHistorical observations:", len(context))

# ---------------------------------
# 3. Load Chronos-2
# ---------------------------------

print("\nLoading Chronos-2 model...")

start_time = time.time()

pipeline = Chronos2Pipeline.from_pretrained(
    "amazon/chronos-2",
    device_map="cpu"
)

print("Model loaded successfully!")
print("Loading time:", round(time.time() - start_time, 2), "seconds")

# ---------------------------------
# 4. Generate a 24-hour forecast
# ---------------------------------

print("\nGenerating forecast...")

start_time = time.time()

quantiles, mean = pipeline.predict_quantiles(
    inputs=[context.to_numpy()],
    prediction_length=24,
    quantile_levels=[0.1, 0.5, 0.9]
)

print("Forecast generated!")
print("Forecast time:", round(time.time() - start_time, 2), "seconds")

# ---------------------------------
# 5. Display predictions
# ---------------------------------
# ---------------------------------
# 5. Display predictions
# ---------------------------------

# Output shape: (series, forecast horizon, quantiles)
quantile_array = quantiles[0].numpy()

print("\nQuantile output shape:", quantile_array.shape)
print("Model quantiles:", pipeline.quantiles)

forecast_df = pd.DataFrame({
    "hour": range(1, 25),
    "lower_10": quantile_array[0, :, 0],
    "median_50": quantile_array[0, :, 1],
    "upper_90": quantile_array[0, :, 2]
})

print("\n24-Hour Electricity Forecast:")
print(forecast_df.round(2).to_string(index=False))

# ---------------------------------
# 6. Save results
# ---------------------------------

forecast_df.to_csv(
    "results/tables/chronos2_test_forecast.csv",
    index=False
)

print("\nForecast saved successfully!")

# ---------------------------------
# 6. Save results
# ---------------------------------

forecast_df.to_csv(
    "results/tables/chronos2_test_forecast.csv",
    index=False
)

print("\nForecast saved successfully!")
