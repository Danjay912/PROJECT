
import pandas as pd
import matplotlib.pyplot as plt

# Clients to inspect
clients = [
    "MT_283",
    "MT_171",
    "MT_263",
    "MT_312",
    "MT_158",
    "MT_329"
]

# Load original dataset
df = pd.read_csv(
    "data/raw/LD2011_2014.txt",
    sep=";",
    decimal=",",
    index_col=0,
    parse_dates=True
)

# Convert selected clients to hourly aggregated values
hourly_data = {}

for client in clients:

    series = df[client].copy()

    hourly = series.resample("h").sum()
    hourly = hourly.iloc[1:-1]

    hourly_data[client] = hourly

# --------------------------------------------------
# Print statistics
# --------------------------------------------------

print("\nCLIENT PROFILE SUMMARY")
print("======================")

for client, series in hourly_data.items():

    print(f"\n{client}")
    print("Mean:", round(series.mean(), 2))
    print("Standard deviation:", round(series.std(), 2))
    print("Minimum:", round(series.min(), 2))
    print("Maximum:", round(series.max(), 2))
    print("Coefficient of variation:",
          round(series.std() / series.mean(), 3))

# --------------------------------------------------
# Plot daily average profiles
# --------------------------------------------------

plt.figure(figsize=(12, 6))

for client, series in hourly_data.items():

    daily_average = series.resample("D").mean()

    plt.plot(
        daily_average.index,
        daily_average.values,
        label=client,
        alpha=0.8
    )

plt.title("Daily Average Electricity Consumption")
plt.xlabel("Date")
plt.ylabel("Hourly Aggregated Consumption")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/figures/selected_client_profiles.png",
    dpi=300
)

plt.show()

print("\nProfile plot saved successfully!")

