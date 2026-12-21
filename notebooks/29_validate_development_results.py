
from pathlib import Path
import pandas as pd

# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FILES = {
    "Chronos": PROJECT_ROOT / "results/tables/chronos2_remaining_clients_development_predictions.csv",
    "Baselines": PROJECT_ROOT / "results/tables/baselines_all_clients_development_predictions.csv",
    "Adapters": PROJECT_ROOT / "results/tables/adapters_all_clients_development_predictions.csv",
}

OUTPUT_DIR = PROJECT_ROOT / "results/tables"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. COLUMN NAME DETECTION
# ============================================================

ALIASES = {
    "client": ["client", "client_id", "series", "series_id"],
    "timestamp": ["timestamp", "datetime", "date", "time"],
    "actual": ["actual", "actual_value", "actual_consumption", "y_true", "target"],
}

def find_column(df, field, filename):
    """Find a column using common alternative names."""

    for candidate in ALIASES[field]:
        for column in df.columns:
            if column.lower().strip() == candidate:
                return column

    raise ValueError(
        f"Could not identify the '{field}' column in {filename}.\n"
        f"Available columns: {list(df.columns)}"
    )


def load_and_standardize(name, path):
    """Load a result file and standardize its key columns."""

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    df = pd.read_csv(path)

    print(f"\n{name} file:")
    print(f"Rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    client_col = find_column(df, "client", name)
    timestamp_col = find_column(df, "timestamp", name)
    actual_col = find_column(df, "actual", name)

    result = df[[client_col, timestamp_col, actual_col]].copy()

    result.columns = ["client", "timestamp", "actual"]

    result["client"] = result["client"].astype(str)
    result["timestamp"] = pd.to_datetime(
        result["timestamp"], errors="coerce"
    )
    result["actual"] = pd.to_numeric(
        result["actual"], errors="coerce"
    )

    if result["timestamp"].isna().any():
        raise ValueError(f"{name}: Some timestamps could not be parsed.")

    if result["actual"].isna().any():
        raise ValueError(f"{name}: Some actual values are missing or invalid.")

    return result


# ============================================================
# 3. LOAD ALL THREE EXPERIMENT FILES
# ============================================================

print("=" * 65)
print("DEVELOPMENT RESULTS VALIDATION")
print("=" * 65)

datasets = {}

for name, path in FILES.items():
    datasets[name] = load_and_standardize(name, path)


# ============================================================
# 4. CHECK DUPLICATES
# ============================================================

print("\n" + "=" * 65)
print("DUPLICATE CHECK")
print("=" * 65)

for name, df in datasets.items():
    duplicates = df.duplicated(
        subset=["client", "timestamp"]
    ).sum()

    print(f"{name}: {duplicates} duplicate client/timestamp records")


# ============================================================
# 5. CHECK CLIENTS AND RECORD COUNTS
# ============================================================

print("\n" + "=" * 65)
print("CLIENT AND RECORD CHECK")
print("=" * 65)

for name, df in datasets.items():
    print(f"\n{name}")
    print("Clients:", sorted(df["client"].unique()))
    print("Records per client:")
    print(df.groupby("client").size().to_string())


# ============================================================
# 6. COMPARE CLIENT/TIMESTAMP ALIGNMENT
# ============================================================

print("\n" + "=" * 65)
print("TIMESTAMP ALIGNMENT")
print("=" * 65)

keys = {}

for name, df in datasets.items():
    keys[name] = set(
        zip(df["client"], df["timestamp"])
    )

reference_name = "Chronos"
reference_keys = keys[reference_name]

alignment_ok = True

for name, current_keys in keys.items():

    missing = reference_keys - current_keys
    extra = current_keys - reference_keys

    print(f"\nComparing {name} with {reference_name}:")
    print("Missing records:", len(missing))
    print("Extra records:", len(extra))

    if missing or extra:
        alignment_ok = False


# ============================================================
# 7. COMPARE ACTUAL VALUES
# ============================================================

print("\n" + "=" * 65)
print("ACTUAL VALUE COMPARISON")
print("=" * 65)

reference = datasets[reference_name].rename(
    columns={"actual": "actual_chronos"}
)

actual_comparison = reference[
    ["client", "timestamp", "actual_chronos"]
].copy()

for name in ["Baselines", "Adapters"]:

    current = datasets[name].rename(
        columns={"actual": f"actual_{name.lower()}"}
    )

    actual_comparison = actual_comparison.merge(
        current[
            ["client", "timestamp", f"actual_{name.lower()}"]
        ],
        on=["client", "timestamp"],
        how="left",
        validate="one_to_one"
    )

for name in ["baselines", "adapters"]:

    comparison_column = f"actual_{name}"

    if comparison_column not in actual_comparison.columns:
        continue

    differences = (
        actual_comparison["actual_chronos"]
        - actual_comparison[comparison_column]
    ).abs()

    maximum_difference = differences.max()

    print(
        f"{name.title()} maximum actual-value difference: "
        f"{maximum_difference:.12f}"
    )

    if maximum_difference > 1e-8:
        alignment_ok = False


# ============================================================
# 8. SAVE VALIDATION REPORT
# ============================================================

report = pd.DataFrame([
    {
        "dataset": name,
        "records": len(df),
        "clients": df["client"].nunique(),
        "duplicates": df.duplicated(
            subset=["client", "timestamp"]
        ).sum(),
        "missing_actual_values": df["actual"].isna().sum(),
    }
    for name, df in datasets.items()
])

report.to_csv(
    OUTPUT_DIR / "development_validation_report.csv",
    index=False
)

actual_comparison.to_csv(
    OUTPUT_DIR / "development_actual_value_comparison.csv",
    index=False
)

print("\n" + "=" * 65)
print("FINAL VALIDATION RESULT")
print("=" * 65)

if alignment_ok:
    print("PASS: All three datasets are aligned.")
    print("Client/timestamp records and actual values match.")
else:
    print("CHECK REQUIRED: Differences were detected.")
    print("Review the output above before combining results.")

print("\nSaved validation report:")
print(OUTPUT_DIR / "development_validation_report.csv")

print("\nSaved actual-value comparison:")
print(OUTPUT_DIR / "development_actual_value_comparison.csv")
