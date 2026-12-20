
import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. Load the original UCI dataset
# --------------------------------------------------

file_path = "data/raw/LD2011_2014.txt"

print("Loading original electricity dataset...")

df = pd.read_csv(
    file_path,
    sep=";",
    decimal=",",
    index_col=0,
    parse_dates=True
)

print("Dataset shape:", df.shape)
print("Number of clients:", df.shape[1])
print("Number of timestamps:", df.shape[0])

# --------------------------------------------------
# 2. Analyse each client
# --------------------------------------------------

results = []

for client in df.columns:

    series = df[client]

    valid = series.dropna()

    missing_count = series.isna().sum()
    zero_count = (valid == 0).sum()

    mean_value = valid.mean()
    std_value = valid.std()

    cv = (
        std_value / mean_value
        if mean_value != 0
        else np.nan
    )

    results.append({
        "client": client,
        "observations": len(valid),
        "missing_values": missing_count,
        "zero_values": zero_count,
        "mean": mean_value,
        "std": std_value,
        "minimum": valid.min(),
        "maximum": valid.max(),
        "coefficient_of_variation": cv
    })

summary = pd.DataFrame(results)

# --------------------------------------------------
# 3. Identify suitable clients
# --------------------------------------------------

suitable = summary[
    (summary["missing_values"] == 0) &
    (summary["zero_values"] == 0) &
    (summary["mean"] > 0)
].copy()

# Sort by consumption variability.
suitable = suitable.sort_values(
    "coefficient_of_variation"
)

print("\n===================================")
print("CLIENT SELECTION ANALYSIS")
print("===================================")

print("Total clients:", len(summary))
print("Clients with no missing values:", 
      (summary["missing_values"] == 0).sum())

print("Clients with no zero values:",
      (summary["zero_values"] == 0).sum())

print("Clients meeting initial quality criteria:",
      len(suitable))

print("\nLowest variability clients:")
print(suitable.head(10).to_string(index=False))

print("\nHighest variability clients:")
print(suitable.tail(10).to_string(index=False))

# --------------------------------------------------
# 4. Save results
# --------------------------------------------------

summary.to_csv(
    "results/tables/client_selection_summary.csv",
    index=False
)

suitable.to_csv(
    "results/tables/suitable_clients.csv",
    index=False
)

print("\nResults saved successfully!")
