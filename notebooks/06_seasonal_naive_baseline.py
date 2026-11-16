
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

# 1. Load the processed hourly dataset
file_path = Path("data/processed/MT_329_hourly.csv")
df = pd.read_csv(file_path, index_col=0, parse_dates=True)

consumption = df["consumption"]

# 2. Define the forecast horizon
forecast_horizon = 24  # Predict the next 24 hours

# 3. Split chronologically
# First 80% for historical data, last 20% for testing
split_index = int(len(consumption) * 0.8)

train = consumption.iloc[:split_index]
test = consumption.iloc[split_index:]

print("===== DATA SPLIT =====")
print("Training readings:", len(train))
print("Testing readings:", len(test))
print("Training ends:", train.index[-1])
print("Testing starts:", test.index[0])

# 4. Generate seasonal naive forecasts
predictions = []

for i in range(0, len(test) - forecast_horizon + 1, forecast_horizon):

    # Use the previous 24 hours to predict the next 24 hours
    previous_day = consumption.iloc[split_index + i - 24:split_index + i]

    predictions.extend(previous_day.values)

# 5. Match predictions with actual values
actual = test.iloc[:len(predictions)].values
predicted = np.array(predictions)

# 6. Calculate evaluation metrics
mae = mean_absolute_error(actual, predicted)
rmse = np.sqrt(mean_squared_error(actual, predicted))

print("\n===== SEASONAL NAIVE RESULTS =====")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("Number of predictions:", len(predicted))

# 7. Save results
results = pd.DataFrame({
    "actual": actual,
    "predicted": predicted
}, index=test.index[:len(predicted)])

output_path = Path("results/tables/seasonal_naive_results.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)
results.to_csv(output_path)

print("\nResults saved to:", output_path)
print("Baseline evaluation completed successfully!")
