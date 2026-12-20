
import json
from pathlib import Path

import pandas as pd

# --------------------------------------------------
# 1. Load experiment configuration
# --------------------------------------------------

config_path = Path("config/selected_clients.json")

with open(config_path, "r", encoding="utf-8") as file:
    config = json.load(file)

clients = config["clients"]

print("Selected clients:", clients)

# --------------------------------------------------
# 2. Load original dataset
# --------------------------------------------------

print("\nLoading original dataset...")

df = pd.read_csv(
    "data/raw/LD2011_2014.txt",
    sep=";",
    decimal=",",
    index_col=0,
    parse_dates=True
)

print("Original dataset shape:", df.shape)

# --------------------------------------------------
# 3. Prepare each client
# --------------------------------------------------

output_folder = Path("data/processed")
output_folder.mkdir(parents=True, exist_ok=True)

summary = []

for client in clients:

    print(f"\nPreparing {client}...")

    if client not in df.columns:
        raise ValueError(f"Client not found: {client}")

    # Extract original 15-minute readings.
    series = df[client].copy()

    # Convert to hourly aggregated values.
    hourly = series.resample("h").sum()

    # Remove incomplete first and last hours.
    hourly = hourly.iloc[1:-1]

    # Check data quality.
    if hourly.isna().any():
        raise ValueError(f"{client} contains missing hourly values.")

    if (hourly <= 0).any():
        raise ValueError(f"{client} contains zero or negative hourly values.")

    if len(hourly) != 35063:
        raise ValueError(
            f"Unexpected number of observations for {client}: {len(hourly)}"
        )

    # Save as a CSV with explicit timestamp column.
    output = pd.DataFrame({
        "timestamp": hourly.index,
        "consumption": hourly.to_numpy()
    })

    output_path = output_folder / f"{client}_hourly.csv"

    output.to_csv(output_path, index=False)

    # Record summary statistics.
    summary.append({
        "client": client,
        "observations": len(hourly),
        "start": hourly.index.min(),
        "end": hourly.index.max(),
        "mean": hourly.mean(),
        "std": hourly.std(),
        "minimum": hourly.min(),
        "maximum": hourly.max(),
        "missing_values": hourly.isna().sum()
    })

    print("Saved:", output_path)
    print("Observations:", len(hourly))

# --------------------------------------------------
# 4. Save preparation summary
# --------------------------------------------------

summary_df = pd.DataFrame(summary)

summary_path = Path("results/tables/selected_clients_summary.csv")
summary_path.parent.mkdir(parents=True, exist_ok=True)

summary_df.to_csv(summary_path, index=False)

print("\n===================================")
print("MULTI-CLIENT DATA PREPARATION")
print("===================================")

print(summary_df.to_string(index=False))

print("\nAll six clients prepared successfully!")
