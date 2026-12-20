
import pandas as pd
import numpy as np

clients = [
    "MT_283",
    "MT_171",
    "MT_263",
    "MT_312",
    "MT_158",
    "MT_329"
]

df = pd.read_csv(
    "data/raw/LD2011_2014.txt",
    sep=";",
    decimal=",",
    index_col=0,
    parse_dates=True
)

print("SELECTED CLIENT QUALITY CHECK")
print("=============================")

for client in clients:

    series = df[client]

    hourly = series.resample("h").sum().iloc[1:-1]

    differences = hourly.diff().abs()

    # Identify unusually large hourly changes.
    threshold = hourly.mean() + 3 * hourly.std()

    unusual_high = (hourly > threshold).sum()

    # Count large changes between consecutive hours.
    change_threshold = differences.mean() + 3 * differences.std()

    unusual_changes = (differences > change_threshold).sum()

    print(f"\n{client}")
    print("Hourly observations:", len(hourly))
    print("Missing values:", hourly.isna().sum())
    print("Zero values:", (hourly == 0).sum())
    print("Negative values:", (hourly < 0).sum())
    print("Unusually high observations:", unusual_high)
    print("Unusually large hourly changes:", unusual_changes)

    # Show the largest hourly changes.
    print("\nLargest hourly changes:")
    print(
        differences.nlargest(3).to_string()
    )

print("\nQuality check completed.")
