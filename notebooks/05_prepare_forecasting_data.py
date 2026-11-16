
import pandas as pd
from pathlib import Path

# 1. Load the original electricity dataset
file_path = Path("data/raw/LD2011_2014.txt")

df = pd.read_csv(
    file_path,
    sep=";",
    decimal=",",
    index_col=0,
    parse_dates=True
)

# 2. Sort readings chronologically
df = df.sort_index()

# 3. Select our chosen electricity client
client_name = "MT_329"
consumption = pd.to_numeric(df[client_name], errors="coerce")

# 4. Check the time interval
print("===== TIME INTERVAL CHECK =====")
print("First reading:", consumption.index[0])
print("Second reading:", consumption.index[1])
print("Time difference:", consumption.index[1] - consumption.index[0])

# 5. Resample into hourly consumption
# 5. Resample into hourly consumption
hourly_consumption = consumption.resample("h").sum()

# 6. Remove incomplete first and last hours
hourly_consumption = hourly_consumption.iloc[1:-1]

# 6. Check the hourly dataset
print("\n===== HOURLY DATASET =====")
print("Total hourly readings:", len(hourly_consumption))
print("Missing hourly readings:", hourly_consumption.isna().sum())
print("Average hourly consumption:", round(hourly_consumption.mean(), 2))
print("Minimum hourly consumption:", round(hourly_consumption.min(), 2))
print("Maximum hourly consumption:", round(hourly_consumption.max(), 2))

# 7. Save the processed dataset
output_path = Path("data/processed/MT_329_hourly.csv")
hourly_consumption.to_csv(output_path, header=["consumption"])

print("\nProcessed dataset saved to:", output_path)
print("Data preparation completed successfully!")