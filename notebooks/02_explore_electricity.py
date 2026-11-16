
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load dataset
file_path = Path("data/raw/LD2011_2014.txt")

df = pd.read_csv(
    file_path,
    sep=";",
    decimal=",",
    index_col=0,
    parse_dates=True
)

# Sort readings chronologically
df = df.sort_index()

# Select the first client
client_name = "MT_329"
consumption = pd.to_numeric(df[client_name], errors="coerce")

print("===== SELECTED CLIENT =====")
print("Client:", client_name)
print("Number of readings:", len(consumption))
print("Average consumption:", consumption.mean())
print("Minimum consumption:", consumption.min())
print("Maximum consumption:", consumption.max())

# Plot the first 7 days
first_week = consumption.iloc[:7 * 24 * 4]

plt.figure(figsize=(14, 5))
plt.plot(first_week.index, first_week.values)
plt.title(f"Electricity Consumption - {client_name} (First 7 Days)")
plt.xlabel("Date")
plt.ylabel("Electricity consumption (kW)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("results/figures/first_week.png", dpi=300)
plt.show()

# Plot average daily consumption
daily_average = consumption.resample("D").mean()

plt.figure(figsize=(14, 5))
plt.plot(daily_average.index, daily_average.values)
plt.title(f"Daily Average Electricity Consumption - {client_name}")
plt.xlabel("Date")
plt.ylabel("Average electricity consumption (kW)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("results/figures/daily_average.png", dpi=300)
plt.show()

print("\nGraphs saved successfully!")
