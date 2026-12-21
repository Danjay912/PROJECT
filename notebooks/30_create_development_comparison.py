
from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results" / "tables"

CHRONOS_FILE = TABLES / "chronos_all_clients_development_predictions.csv"
BASELINE_FILE = TABLES / "baselines_all_clients_development_predictions.csv"
ADAPTER_FILE = TABLES / "adapters_all_clients_development_predictions.csv"

EXPECTED_CLIENTS = [
    "MT_329", "MT_283", "MT_171",
    "MT_263", "MT_312", "MT_158"
]

OUTPUT_LONG = TABLES / "development_comparison_by_client.csv"
OUTPUT_WIDE = TABLES / "development_comparison_summary.csv"
OUTPUT_OVERALL = TABLES / "development_overall_summary.csv"

# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 65)
print("DEVELOPMENT MODEL COMPARISON")
print("=" * 65)

for path in [CHRONOS_FILE, BASELINE_FILE, ADAPTER_FILE]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

chronos = pd.read_csv(CHRONOS_FILE)
baselines = pd.read_csv(BASELINE_FILE)
adapters = pd.read_csv(ADAPTER_FILE)

# ============================================================
# 3. PREPARE DATA
# ============================================================

KEYS = ["client", "timestamp"]

chronos = chronos[
    KEYS + ["actual", "prediction"]
].rename(columns={
    "prediction": "Frozen Chronos-2"
})

baselines = baselines[
    KEYS + ["actual", "seasonal_naive", "gradient_boosting"]
].rename(columns={
    "seasonal_naive": "Seasonal Naive",
    "gradient_boosting": "Gradient Boosting"
})

adapters = adapters[
    KEYS + [
        "actual",
        "ridge_prediction",
        "horizon_bias_prediction"
    ]
].rename(columns={
    "ridge_prediction": "Ridge Adapter",
    "horizon_bias_prediction": "Horizon Bias Adapter"
})

# Convert data types consistently.
for df in [chronos, baselines, adapters]:
    df["client"] = df["client"].astype(str)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    for column in df.columns:
        if column not in KEYS and column != "client":
            df[column] = pd.to_numeric(df[column], errors="coerce")

# ============================================================
# 4. MERGE ALL FIVE MODELS
# ============================================================

combined = chronos.merge(
    baselines.drop(columns=["actual"]),
    on=KEYS,
    how="inner",
    validate="one_to_one"
)

combined = combined.merge(
    adapters.drop(columns=["actual"]),
    on=KEYS,
    how="inner",
    validate="one_to_one"
)

if len(combined) != 4320:
    raise ValueError(
        f"Expected 4320 combined records, found {len(combined)}."
    )

if sorted(combined["client"].unique()) != sorted(EXPECTED_CLIENTS):
    raise ValueError("The combined dataset does not contain all six clients.")

if combined.isna().any().any():
    raise ValueError("Missing values found after merging.")

print("\nCombined dataset:")
print("Records:", len(combined))
print("Clients:", combined["client"].nunique())

# ============================================================
# 5. VERIFY ACTUAL VALUES
# ============================================================

actual_checks = [
    (chronos, "Chronos"),
    (baselines, "Baselines"),
    (adapters, "Adapters")
]

for df, name in actual_checks:
    check = combined[KEYS + ["actual"]].merge(
        df[KEYS + ["actual"]],
        on=KEYS,
        suffixes=("_combined", "_source"),
        validate="one_to_one"
    )

    difference = (
        check["actual_combined"] - check["actual_source"]
    ).abs().max()

    if difference > 1e-8:
        raise ValueError(f"Actual values do not match in {name}.")

# ============================================================
# 6. CALCULATE METRICS FOR EACH CLIENT AND MODEL
# ============================================================

models = [
    "Seasonal Naive",
    "Gradient Boosting",
    "Frozen Chronos-2",
    "Ridge Adapter",
    "Horizon Bias Adapter"
]

rows = []

for client in EXPECTED_CLIENTS:

    client_data = combined[
        combined["client"] == client
    ].copy()

    actual = client_data["actual"].to_numpy()

    for model in models:

        predictions = client_data[model].to_numpy()

        errors = actual - predictions

        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors ** 2))

        rows.append({
            "client": client,
            "model": model,
            "observations": len(client_data),
            "MAE": mae,
            "RMSE": rmse
        })

metrics = pd.DataFrame(rows)

# ============================================================
# 7. CALCULATE MAE CHANGE VS FROZEN CHRONOS-2
# ============================================================

chronos_mae = (
    metrics[metrics["model"] == "Frozen Chronos-2"]
    [["client", "MAE"]]
    .rename(columns={"MAE": "chronos_MAE"})
)

metrics = metrics.merge(
    chronos_mae,
    on="client",
    how="left"
)

metrics["MAE_change_vs_Chronos_percent"] = (
    (metrics["MAE"] - metrics["chronos_MAE"])
    / metrics["chronos_MAE"]
) * 100

metrics = metrics.drop(columns=["chronos_MAE"])

# ============================================================
# 8. CREATE WIDE COMPARISON TABLE
# ============================================================

wide = metrics.pivot(
    index="client",
    columns="model",
    values=["MAE", "RMSE"]
)

wide.columns = [
    f"{metric}_{model.replace(' ', '_')}"
    for metric, model in wide.columns
]

wide = wide.reset_index()

# ============================================================
# 9. CALCULATE OVERALL SUMMARY
# ============================================================

overall_rows = []

for model in models:

    model_metrics = metrics[
        metrics["model"] == model
    ]

    prediction_errors = []

    for client in EXPECTED_CLIENTS:

        client_data = combined[
            combined["client"] == client
        ]

        errors = (
            client_data["actual"].to_numpy()
            - client_data[model].to_numpy()
        )

        prediction_errors.extend(errors)

    prediction_errors = np.asarray(prediction_errors)

    pooled_mae = np.mean(np.abs(prediction_errors))
    pooled_rmse = np.sqrt(np.mean(prediction_errors ** 2))

    overall_rows.append({
        "model": model,

        # Average of the six client-level metrics.
        "macro_average_MAE": model_metrics["MAE"].mean(),
        "macro_average_RMSE": model_metrics["RMSE"].mean(),

        # Calculated across all 4320 observations together.
        "pooled_MAE": pooled_mae,
        "pooled_RMSE": pooled_rmse
    })

overall = pd.DataFrame(overall_rows)

# ============================================================
# 10. SAVE RESULTS
# ============================================================

metrics.to_csv(OUTPUT_LONG, index=False)
wide.to_csv(OUTPUT_WIDE, index=False)
overall.to_csv(OUTPUT_OVERALL, index=False)

# ============================================================
# 11. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 65)
print("CLIENT-LEVEL RESULTS")
print("=" * 65)

print(
    metrics[
        [
            "client",
            "model",
            "observations",
            "MAE",
            "RMSE",
            "MAE_change_vs_Chronos_percent"
        ]
    ].round(4).to_string(index=False)
)

print("\n" + "=" * 65)
print("OVERALL MODEL SUMMARY")
print("=" * 65)

print(overall.round(4).to_string(index=False))

print("\n" + "=" * 65)
print("FILES SAVED")
print("=" * 65)

print(OUTPUT_LONG)
print(OUTPUT_WIDE)
print(OUTPUT_OVERALL)

print("\nDevelopment comparison completed successfully.")
