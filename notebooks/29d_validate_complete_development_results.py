
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results" / "tables"

ADAPTER_FILE = TABLES / "adapters_all_clients_development_predictions.csv"
BASELINE_FILE = TABLES / "baselines_all_clients_development_predictions.csv"
CHRONOS_FILE = TABLES / "chronos2_remaining_clients_development_predictions.csv"

EXPECTED_CLIENTS = [
    "MT_329", "MT_283", "MT_171",
    "MT_263", "MT_312", "MT_158"
]

print("=" * 65)
print("COMPLETE DEVELOPMENT RESULTS VALIDATION")
print("=" * 65)

# ------------------------------------------------------------
# 1. LOAD FILES
# ------------------------------------------------------------

for path in [ADAPTER_FILE, BASELINE_FILE, CHRONOS_FILE]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

adapters = pd.read_csv(ADAPTER_FILE)
baselines = pd.read_csv(BASELINE_FILE)
chronos_independent = pd.read_csv(CHRONOS_FILE)

# The adapter experiment also contains the frozen Chronos
# predictions for all six clients.
chronos_all = adapters[
    ["client", "timestamp", "actual", "chronos_prediction"]
].copy()

chronos_all = chronos_all.rename(
    columns={"chronos_prediction": "prediction"}
)

# ------------------------------------------------------------
# 2. STANDARDIZE KEYS AND VALUES
# ------------------------------------------------------------

def standardize(df, name, prediction_column=None):

    result = df.copy()

    required = ["client", "timestamp", "actual"]

    for column in required:
        if column not in result.columns:
            raise ValueError(
                f"{name} is missing required column: {column}"
            )

    result["client"] = result["client"].astype(str)
    result["timestamp"] = pd.to_datetime(
        result["timestamp"], errors="coerce"
    )
    result["actual"] = pd.to_numeric(
        result["actual"], errors="coerce"
    )

    if result["timestamp"].isna().any():
        raise ValueError(f"{name}: Invalid timestamps found.")

    if result["actual"].isna().any():
        raise ValueError(f"{name}: Invalid actual values found.")

    if prediction_column:
        if prediction_column not in result.columns:
            raise ValueError(
                f"{name} is missing {prediction_column}"
            )

        result[prediction_column] = pd.to_numeric(
            result[prediction_column], errors="coerce"
        )

        if result[prediction_column].isna().any():
            raise ValueError(
                f"{name}: Invalid prediction values found."
            )

    return result


chronos_all = standardize(
    chronos_all, "Complete Chronos", "prediction"
)

baselines = standardize(
    baselines, "Baselines"
)

adapters = standardize(
    adapters, "Adapters", "chronos_prediction"
)

chronos_independent = standardize(
    chronos_independent, "Independent Chronos", "prediction"
)

# ------------------------------------------------------------
# 3. CHECK CLIENTS AND RECORD COUNTS
# ------------------------------------------------------------

print("\nCLIENT AND RECORD COUNTS")

for name, df in [
    ("Complete Chronos", chronos_all),
    ("Baselines", baselines),
    ("Adapters", adapters),
]:

    print(f"\n{name}")
    print("Clients:", sorted(df["client"].unique()))
    print("Records per client:")
    print(df.groupby("client").size().to_string())

    actual_clients = sorted(df["client"].unique())

    if actual_clients != sorted(EXPECTED_CLIENTS):
        print("WARNING: Client list does not match expected list.")

# ------------------------------------------------------------
# 4. CHECK DUPLICATES
# ------------------------------------------------------------

print("\nDUPLICATE CHECK")

for name, df in [
    ("Complete Chronos", chronos_all),
    ("Baselines", baselines),
    ("Adapters", adapters),
]:

    duplicates = df.duplicated(
        subset=["client", "timestamp"]
    ).sum()

    print(f"{name}: {duplicates}")

    if duplicates:
        raise ValueError(f"{name} contains duplicate records.")

# ------------------------------------------------------------
# 5. CHECK TIMESTAMP ALIGNMENT
# ------------------------------------------------------------

def make_keys(df):
    return set(zip(df["client"], df["timestamp"]))


chronos_keys = make_keys(chronos_all)
baseline_keys = make_keys(baselines)
adapter_keys = make_keys(adapters)

print("\nTIMESTAMP ALIGNMENT")

for name, keys in [
    ("Baselines", baseline_keys),
    ("Adapters", adapter_keys),
]:

    missing = chronos_keys - keys
    extra = keys - chronos_keys

    print(f"\nComplete Chronos vs {name}")
    print("Missing:", len(missing))
    print("Extra:", len(extra))

# ------------------------------------------------------------
# 6. CHECK ACTUAL VALUES
# ------------------------------------------------------------

print("\nACTUAL VALUE COMPARISON")

chronos_actual = chronos_all[
    ["client", "timestamp", "actual"]
].rename(columns={"actual": "actual_chronos"})

baseline_actual = baselines[
    ["client", "timestamp", "actual"]
].rename(columns={"actual": "actual_baselines"})

adapter_actual = adapters[
    ["client", "timestamp", "actual"]
].rename(columns={"actual": "actual_adapters"})

actual_check = chronos_actual.merge(
    baseline_actual,
    on=["client", "timestamp"],
    how="outer",
    validate="one_to_one"
)

actual_check = actual_check.merge(
    adapter_actual,
    on=["client", "timestamp"],
    how="outer",
    validate="one_to_one"
)

for column in ["actual_baselines", "actual_adapters"]:

    differences = (
        actual_check["actual_chronos"]
        - actual_check[column]
    ).abs()

    print(
        f"{column}: maximum difference = "
        f"{differences.max():.12f}"
    )

# ------------------------------------------------------------
# 7. COMPARE INDEPENDENT CHRONOS PREDICTIONS
# ------------------------------------------------------------

print("\nINDEPENDENT CHRONOS PREDICTION COMPARISON")

independent = chronos_independent[
    ["client", "timestamp", "prediction"]
].rename(
    columns={"prediction": "independent_prediction"}
)

complete = chronos_all[
    ["client", "timestamp", "prediction"]
].rename(
    columns={"prediction": "complete_prediction"}
)

prediction_check = complete.merge(
    independent,
    on=["client", "timestamp"],
    how="inner",
    validate="one_to_one"
)

prediction_check["absolute_difference"] = (
    prediction_check["complete_prediction"]
    - prediction_check["independent_prediction"]
).abs()

print("Independent records compared:", len(prediction_check))

if len(prediction_check):
    print(
        "Maximum prediction difference:",
        f"{prediction_check['absolute_difference'].max():.12f}"
    )

    print(
        "Mean prediction difference:",
        f"{prediction_check['absolute_difference'].mean():.12f}"
    )

# ------------------------------------------------------------
# 8. SAVE COMPLETE CHRONOS DATASET
# ------------------------------------------------------------

chronos_all.to_csv(
    TABLES / "chronos_all_clients_development_predictions.csv",
    index=False
)

prediction_check.to_csv(
    TABLES / "chronos_independent_prediction_check.csv",
    index=False
)

actual_check.to_csv(
    TABLES / "complete_development_actual_value_check.csv",
    index=False
)

# ------------------------------------------------------------
# 9. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("VALIDATION SUMMARY")
print("=" * 65)

all_clients_ok = (
    sorted(chronos_all["client"].unique())
    == sorted(EXPECTED_CLIENTS)
    and sorted(baselines["client"].unique())
    == sorted(EXPECTED_CLIENTS)
    and sorted(adapters["client"].unique())
    == sorted(EXPECTED_CLIENTS)
)

counts_ok = all(
    len(df) == 4320
    for df in [chronos_all, baselines, adapters]
)

alignment_ok = (
    chronos_keys == baseline_keys == adapter_keys
)

actuals_ok = (
    actual_check[
        ["actual_chronos", "actual_baselines", "actual_adapters"]
    ].notna().all().all()
    and (
        actual_check["actual_chronos"]
        - actual_check["actual_baselines"]
    ).abs().max() <= 1e-8
    and (
        actual_check["actual_chronos"]
        - actual_check["actual_adapters"]
    ).abs().max() <= 1e-8
)

predictions_ok = (
    len(prediction_check) == 2880
    and prediction_check["absolute_difference"].max() <= 1e-6
)

checks = {
    "All six clients present": all_clients_ok,
    "4320 records per dataset": counts_ok,
    "Timestamp alignment": alignment_ok,
    "Actual values match": actuals_ok,
    "Independent Chronos predictions match": predictions_ok,
}

for label, passed in checks.items():
    print(f"{'PASS' if passed else 'CHECK'}: {label}")

print("\nSaved:")
print(TABLES / "chronos_all_clients_development_predictions.csv")
print(TABLES / "chronos_independent_prediction_check.csv")
print(TABLES / "complete_development_actual_value_check.csv")

print("\nValidation script completed.")
