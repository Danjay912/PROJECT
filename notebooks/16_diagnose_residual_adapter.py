
import numpy as np
import pandas as pd

# Load adapter predictions
df = pd.read_csv(
    "results/tables/chronos_residual_adapter_predictions.csv"
)

df["timestamp"] = pd.to_datetime(df["timestamp"])

# Actual residual: actual minus original forecast
df["original_residual"] = (
    df["actual"] - df["prediction"]
)

# Adapter correction
df["correction"] = df["estimated_residual"]

# Remaining residual after correction
df["corrected_residual"] = (
    df["actual"] - df["corrected_prediction"]
)

print("===================================")
print("1. OVERALL RESIDUAL DIAGNOSTICS")
print("===================================")

print(
    "Original mean residual:",
    round(df["original_residual"].mean(), 4)
)

print(
    "Original residual standard deviation:",
    round(df["original_residual"].std(), 4)
)

print(
    "Average adapter correction:",
    round(df["correction"].mean(), 4)
)

print(
    "Average absolute correction:",
    round(df["correction"].abs().mean(), 4)
)

print(
    "Corrected mean residual:",
    round(df["corrected_residual"].mean(), 4)
)

print("\n===================================")
print("2. RESIDUALS BY FORECAST HORIZON")
print("===================================")

horizon_results = df.groupby("horizon").agg(
    mean_residual=("original_residual", "mean"),
    residual_std=("original_residual", "std"),
    mean_correction=("correction", "mean"),
    mae_before=("original_residual", lambda x: x.abs().mean()),
    mae_after=("corrected_residual", lambda x: x.abs().mean())
)

print(horizon_results.round(3))

horizon_results.to_csv(
    "results/tables/adapter_diagnostics_by_horizon.csv"
)

print("\n===================================")
print("3. RESIDUALS BY HOUR OF DAY")
print("===================================")

df["hour"] = df["timestamp"].dt.hour

hour_results = df.groupby("hour").agg(
    mean_residual=("original_residual", "mean"),
    mean_correction=("correction", "mean"),
    mae_before=("original_residual", lambda x: x.abs().mean()),
    mae_after=("corrected_residual", lambda x: x.abs().mean())
)

print(hour_results.round(3))

hour_results.to_csv(
    "results/tables/adapter_diagnostics_by_hour.csv"
)

print("\n===================================")
print("4. PERFORMANCE BY TEST WINDOW")
print("===================================")

window_results = df.groupby("window").agg(
    mae_before=("original_residual", lambda x: x.abs().mean()),
    mae_after=("corrected_residual", lambda x: x.abs().mean()),
    average_correction=("correction", "mean")
)

window_results["mae_change"] = (
    window_results["mae_after"]
    - window_results["mae_before"]
)

print(window_results.round(3))

window_results.to_csv(
    "results/tables/adapter_diagnostics_by_window.csv"
)

print("\n===================================")
print("5. RESIDUAL PREDICTABILITY")
print("===================================")

correlation = df[
    ["original_residual", "correction"]
].corr().iloc[0, 1]

print(
    "Correlation between actual residual and adapter correction:",
    round(correlation, 4)
)

print("\nPositive MAE change means the adapter made")
print("that window worse. Negative means it improved it.")

print("\nDiagnostic files saved successfully!")

