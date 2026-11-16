
import pandas as pd
import numpy as np
from pathlib import Path

# Load electricity dataset
file_path = Path("data/raw/LD2011_2014.txt")

df = pd.read_csv(
    file_path,
    sep=";",
    decimal=",",
    index_col=0,
    parse_dates=True
)

df = df.sort_index()

# Select our candidate client
client_name = "MT_329"
consumption = pd.to_numeric(df[client_name], errors="coerce")

# Create a time series
print("\n===== BASIC INFORMATION =====")
print("Client:", client_name)
print("Start date:", consumption.index.min())
print("End date:", consumption.index.max())
print("Total readings:", len(consumption))
print("Missing values:", consumption.isna().sum())
print("Zero readings:", (consumption == 0).sum())

# Statistical analysis
print("\n===== STATISTICAL ANALYSIS =====")
print("Mean:", round(consumption.mean(), 2))
print("Median:", round(consumption.median(), 2))
print("Standard deviation:", round(consumption.std(), 2))
print("Minimum:", round(consumption.min(), 2))
print("Maximum:", round(consumption.max(), 2))
print("Coefficient of variation:",
      round(consumption.std() / consumption.mean() * 100, 2), "%")

# Hourly consumption pattern
hourly_average = consumption.groupby(
    consumption.index.hour
).mean()

print("\n===== HOURLY AVERAGE =====")
print(hourly_average.round(2).to_string())

# Weekly consumption pattern
weekday_average = consumption.groupby(consumption.index.day_of_week).mean()

weekday_names = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

weekday_average.index = weekday_names

print("\n===== WEEKDAY AVERAGE =====")
print(weekday_average.round(2).to_string())

# Daily consumption summary
daily_average = consumption.resample("D").mean()

print("\n===== DAILY SUMMARY =====")
print("Average daily consumption:", round(daily_average.mean(), 2))
print("Daily standard deviation:", round(daily_average.std(), 2))
print("Daily 95th percentile:", round(daily_average.quantile(0.95), 2))

# Save hourly and weekly patterns
hourly_average.to_csv("results/hourly_average.csv")
weekday_average.to_csv("results/weekday_average.csv")

print("\nAnalysis completed successfully!")
