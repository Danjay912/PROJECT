
import pandas as pd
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

df = df.sort_index()

# Calculate statistics for every client
results = []

for client in df.columns:
    values = pd.to_numeric(df[client], errors="coerce")

    results.append({
        "Client": client,
        "Nonzero_Percentage": (values > 0).mean() * 100,
        "Zero_Percentage": (values == 0).mean() * 100,
        "Average": values.mean(),
        "Maximum": values.max(),
        "First_Nonzero": (
            values[values > 0].index.min()
            if (values > 0).any() else None
        )
    })

# Create a results table
summary = pd.DataFrame(results)

# Prioritise clients with the highest percentage
# of non-zero readings
summary = summary.sort_values(
    by="Nonzero_Percentage",
    ascending=False
)


# Show complete top 20 clients
pd.set_option("display.max_rows", 25)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

print("\n===== TOP 20 CLIENTS =====")
print(
    summary.head(20).round(2).to_string(index=False)
)

# Save complete analysis
summary.to_csv(
    "results/client_quality_analysis.csv",
    index=False
)

print("\nFull client analysis saved!")

# Compare variability among the top 20 clients
top_clients = summary.head(20)["Client"].tolist()

print("\n===== CONSUMPTION VARIABILITY =====")

for client in top_clients:
    values = pd.to_numeric(df[client], errors="coerce")

    print(
        f"{client}: "
        f"Mean={values.mean():.2f}, "
        f"Std={values.std():.2f}, "
        f"Median={values.median():.2f}, "
        f"95th percentile={values.quantile(0.95):.2f}"
    )

