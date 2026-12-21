
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "tables"

results = []

def calculate_metrics(client, model, actual, prediction):
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)

    if len(actual) != len(prediction):
        raise ValueError(f"Length mismatch: {client}, {model}")

    if not np.isfinite(actual).all() or not np.isfinite(prediction).all():
        raise ValueError(f"Invalid values: {client}, {model}")

    error = actual - prediction

    results.append({
        "client": client,
        "model": model,
        "observations": len(actual),
        "MAE": np.mean(np.abs(error)),
        "RMSE": np.sqrt(np.mean(error ** 2))
    })



def load_file(filename):
    path = RESULTS / filename

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Combined files contain multiple clients with identical timestamps.
    # Therefore, check client + timestamp when a client column exists.
    if "client" in df.columns:
        duplicate_columns = ["client", "timestamp"]
    else:
        duplicate_columns = ["timestamp"]

    if df.duplicated(duplicate_columns).any():
        raise ValueError(f"Duplicate records in {filename}")

    return df.sort_values(
        duplicate_columns
    ).reset_index(drop=True)



def add_client_results(client, chronos, baselines, ridge, bias):
    # Check that all files contain identical timestamps and actual values.
    reference = chronos[["timestamp", "actual"]].copy()

    for name, df in [
        ("Baselines", baselines),
        ("Ridge", ridge),
        ("Horizon Bias", bias)
    ]:
        check = reference.merge(
            df[["timestamp", "actual"]],
            on="timestamp",
            how="outer",
            suffixes=("_reference", "_other"),
            indicator=True
        )

        if not (check["_merge"] == "both").all():
            raise ValueError(f"Timestamp mismatch: {client}, {name}")

        if not np.allclose(
            check["actual_reference"],
            check["actual_other"],
            rtol=1e-7,
            atol=1e-5
        ):
            raise ValueError(f"Actual-value mismatch: {client}, {name}")

    actual = chronos["actual"]

    calculate_metrics(
        client, "Frozen Chronos-2",
        actual, chronos["prediction"]
    )

    calculate_metrics(
        client, "Seasonal Naive",
        actual, baselines["seasonal_naive_prediction"]
        if "seasonal_naive_prediction" in baselines.columns
        else baselines["prediction"]
    )

    calculate_metrics(
        client, "Gradient Boosting",
        actual, baselines["gradient_boosting_prediction"]
        if "gradient_boosting_prediction" in baselines.columns
        else baselines["prediction"]
    )

    calculate_metrics(
        client, "Ridge Adapter",
        actual, ridge["corrected_prediction"]
    )

    calculate_metrics(
        client, "Horizon Bias Adapter",
        actual, bias["corrected_prediction"]
    )


# ---------------------------------------------------------
# MT_329
# ---------------------------------------------------------

print("Loading MT_329...")

mt329_chronos = load_file("chronos_final_test_forecasts.csv")
mt329_seasonal = load_file("seasonal_naive_final_predictions.csv")
mt329_gb = load_file("gradient_boosting_final_predictions.csv")
mt329_ridge = load_file("ridge_adapter_final_predictions.csv")
mt329_bias = load_file("horizon_bias_final_predictions.csv")

mt329_baselines = mt329_seasonal.merge(
    mt329_gb[["timestamp", "prediction"]],
    on="timestamp",
    suffixes=("_seasonal", "_gb")
)

mt329_baselines = mt329_baselines.rename(columns={
    "prediction_seasonal": "seasonal_naive_prediction",
    "prediction_gb": "gradient_boosting_prediction"
})

add_client_results(
    "MT_329",
    mt329_chronos,
    mt329_baselines,
    mt329_ridge,
    mt329_bias
)


# ---------------------------------------------------------
# Remaining five clients
# ---------------------------------------------------------

print("Loading remaining five clients...")

chronos = load_file("chronos_remaining_clients_final_predictions.csv")
baselines = load_file("baselines_remaining_clients_final_predictions.csv")
ridge = load_file("ridge_adapter_remaining_clients_final_predictions.csv")
bias = load_file("horizon_bias_remaining_clients_final_predictions.csv")

for client in ["MT_283", "MT_171", "MT_263", "MT_312", "MT_158"]:

    add_client_results(
        client,
        chronos[chronos["client"] == client].copy(),
        baselines[baselines["client"] == client].copy(),
        ridge[ridge["client"] == client].copy(),
        bias[bias["client"] == client].copy()
    )


# ---------------------------------------------------------
# Compare independently calculated metrics with summary
# ---------------------------------------------------------

recalculated = pd.DataFrame(results)

recalculated = recalculated.sort_values(
    ["client", "model"]
).reset_index(drop=True)

summary_path = RESULTS / "final_six_client_comparison.csv"
original = pd.read_csv(summary_path)

comparison = recalculated.merge(
    original,
    on=["client", "model"],
    how="outer",
    suffixes=("_recalculated", "_original"),
    indicator=True
)

comparison["MAE_difference"] = (
    comparison["MAE_recalculated"] - comparison["MAE_original"]
)

comparison["RMSE_difference"] = (
    comparison["RMSE_recalculated"] - comparison["RMSE_original"]
)

print("\n" + "=" * 75)
print("INDEPENDENTLY RECALCULATED FINAL METRICS")
print("=" * 75)

print(recalculated.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

print("\n" + "=" * 75)
print("COMPARISON WITH ORIGINAL SUMMARY")
print("=" * 75)

print(comparison[
    [
        "client", "model", "_merge",
        "MAE_difference", "RMSE_difference"
    ]
].to_string(index=False, float_format=lambda x: f"{x:.8f}"))

valid_rows = comparison["_merge"] == "both"

metrics_match = (
    valid_rows.all()
    and np.allclose(
        comparison["MAE_recalculated"],
        comparison["MAE_original"],
        atol=0.0001,
        rtol=0
    )
    and np.allclose(
        comparison["RMSE_recalculated"],
        comparison["RMSE_original"],
        atol=0.0001,
        rtol=0
    )
)

print("\n" + "=" * 75)

if metrics_match:
    print("PASS: All independently recalculated metrics match.")
else:
    print("WARNING: Some metrics do not match the original summary.")
    print("Investigate the differences before publication.")

output_path = RESULTS / "independently_recalculated_final_metrics.csv"
recalculated.to_csv(output_path, index=False)

print("\nSaved:", output_path)
