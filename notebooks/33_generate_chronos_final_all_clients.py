
from pathlib import Path
import json
import numpy as np
import pandas as pd

from chronos import Chronos2Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================================================
# 1. PROJECT PATHS AND SETTINGS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CONFIG_PATH = PROJECT_ROOT / "config" / "selected_clients.json"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results" / "tables"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = json.load(file)

ALL_CLIENTS = config["clients"]

# MT_329 already has completed final-test forecasts.
# We deliberately exclude it to avoid overwriting those results.
CLIENTS = [client for client in ALL_CLIENTS if client != "MT_329"]

PREDICTION_LENGTH = config["prediction_length"]
TRAINING_SPLIT = config["training_split"]
DEVELOPMENT_WINDOWS = config["development_windows"]
FINAL_TEST_WINDOWS = config["final_test_windows"]
CONTEXT_LENGTH = config["chronos_context_hours"]

EXPECTED_OBSERVATIONS = PREDICTION_LENGTH * FINAL_TEST_WINDOWS

print("=" * 65)
print("CHRONOS-2 FINAL TEST: REMAINING FIVE CLIENTS")
print("=" * 65)

print(f"Clients: {CLIENTS}")
print(f"Context length: {CONTEXT_LENGTH} hours")
print(f"Forecast horizon: {PREDICTION_LENGTH} hours")
print(f"Final-test windows: {FINAL_TEST_WINDOWS}")
print(f"Expected observations per client: {EXPECTED_OBSERVATIONS}")


# ============================================================
# 2. LOAD CHRONOS-2
# ============================================================

print("\nLoading Chronos-2...")

pipeline = Chronos2Pipeline.from_pretrained(
    "amazon/chronos-2",
    device_map="cpu"
)

print("Chronos-2 loaded successfully.")


# ============================================================
# 3. GENERATE FINAL-TEST FORECASTS
# ============================================================

all_predictions = []
all_metrics = []

reference_timestamps = None

for client in CLIENTS:

    print("\n" + "=" * 65)
    print(f"Processing client: {client}")
    print("=" * 65)

    # --------------------------------------------------------
    # Load hourly data
    # --------------------------------------------------------

    data_path = DATA_DIR / f"{client}_hourly.csv"

    if not data_path.exists():
        raise FileNotFoundError(f"Missing dataset: {data_path}")

    df = pd.read_csv(data_path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    if df["timestamp"].duplicated().any():
        raise ValueError(f"Duplicate timestamps found for {client}.")

    if df["timestamp"].isna().any():
        raise ValueError(f"Missing timestamps found for {client}.")

    if len(df) != 35063:
        raise ValueError(
            f"{client} has {len(df)} observations; expected 35063."
        )

    values = df["consumption"].to_numpy(dtype=np.float32)
    timestamps = df["timestamp"]

    if not np.isfinite(values).all():
        raise ValueError(f"Invalid consumption values found for {client}.")

    # --------------------------------------------------------
    # Calculate the chronological split
    # --------------------------------------------------------

    split_index = int(len(df) * TRAINING_SPLIT)

    final_start = (
        split_index
        + DEVELOPMENT_WINDOWS * PREDICTION_LENGTH
    )

    final_end = (
        final_start
        + FINAL_TEST_WINDOWS * PREDICTION_LENGTH
    )

    if final_end > len(df):
        raise ValueError(f"Final-test range exceeds data for {client}.")

    if final_end - final_start != EXPECTED_OBSERVATIONS:
        raise ValueError(f"Incorrect final-test size for {client}.")

    client_timestamps = timestamps.iloc[final_start:final_end].reset_index(drop=True)

    # Ensure all clients use identical final-test timestamps.
    if reference_timestamps is None:
        reference_timestamps = client_timestamps
    elif not client_timestamps.equals(reference_timestamps):
        raise ValueError(
            f"Final-test timestamps do not match for {client}."
        )

    print(f"Final-test start: {client_timestamps.iloc[0]}")
    print(f"Final-test end:   {client_timestamps.iloc[-1]}")

    # --------------------------------------------------------
    # Forecast 30 consecutive 24-hour windows
    # --------------------------------------------------------

    client_predictions = []

    for window in range(FINAL_TEST_WINDOWS):

        forecast_start = final_start + window * PREDICTION_LENGTH
        forecast_end = forecast_start + PREDICTION_LENGTH

        # Only observations before the forecast start are used.
        context_start = max(0, forecast_start - CONTEXT_LENGTH)
        context = values[context_start:forecast_start].copy()

        if len(context) != CONTEXT_LENGTH:
            raise ValueError(
                f"Incorrect context length for {client}, window {window + 31}."
            )

        quantiles, mean = pipeline.predict_quantiles(
            inputs=[context],
            prediction_length=PREDICTION_LENGTH,
            quantile_levels=[0.1, 0.5, 0.9]
        )

        forecast_array = quantiles[0].numpy()

        # Median forecast and 10th/90th percentile bounds.
        prediction = forecast_array[0, :, 1]
        lower_10 = forecast_array[0, :, 0]
        upper_90 = forecast_array[0, :, 2]

        actual = values[forecast_start:forecast_end]

        if len(actual) != PREDICTION_LENGTH:
            raise ValueError(
                f"Incorrect forecast window size for {client}."
            )

        window_timestamps = timestamps.iloc[
            forecast_start:forecast_end
        ]

        forecast_origin = timestamps.iloc[forecast_start - 1]

        for horizon in range(PREDICTION_LENGTH):

            actual_value = float(actual[horizon])
            predicted_value = float(prediction[horizon])

            client_predictions.append({
                "client": client,
                "timestamp": window_timestamps.iloc[horizon],
                "forecast_origin": forecast_origin,
                "period": "final_test",
                "window": window + 31,
                "horizon": horizon + 1,
                "actual": actual_value,
                "prediction": predicted_value,
                "residual": actual_value - predicted_value,
                "lower_10": float(lower_10[horizon]),
                "upper_90": float(upper_90[horizon])
            })

        print(
            f"Completed window {window + 31}/{FINAL_TEST_WINDOWS + 30}"
        )

    # --------------------------------------------------------
    # Calculate client metrics
    # --------------------------------------------------------

    client_df = pd.DataFrame(client_predictions)

    mae = mean_absolute_error(
        client_df["actual"],
        client_df["prediction"]
    )

    rmse = np.sqrt(
        mean_squared_error(
            client_df["actual"],
            client_df["prediction"]
        )
    )

    metrics = {
        "client": client,
        "model": "Frozen Chronos-2",
        "forecast_windows": FINAL_TEST_WINDOWS,
        "observations": len(client_df),
        "MAE": mae,
        "RMSE": rmse
    }

    all_predictions.append(client_df)
    all_metrics.append(metrics)

    # Save an individual file for this client.
    individual_path = (
        RESULTS_DIR / f"chronos_{client}_final_test_predictions.csv"
    )

    client_df.to_csv(individual_path, index=False)

    print(f"\n{client} results:")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"Saved: {individual_path}")


# ============================================================
# 4. SAVE COMBINED RESULTS
# ============================================================

combined_predictions = pd.concat(
    all_predictions,
    ignore_index=True
)

combined_metrics = pd.DataFrame(all_metrics)

predictions_path = (
    RESULTS_DIR / "chronos_remaining_clients_final_predictions.csv"
)

metrics_path = (
    RESULTS_DIR / "chronos_remaining_clients_final_metrics.csv"
)

combined_predictions.to_csv(predictions_path, index=False)
combined_metrics.to_csv(metrics_path, index=False)


# ============================================================
# 5. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("CHRONOS-2 FINAL TEST SUMMARY")
print("=" * 65)

print(combined_metrics.to_string(index=False))

print("\nTotal clients evaluated:", len(combined_metrics))
print("Total forecast observations:", len(combined_predictions))

print("\nSaved files:")
print(predictions_path)
print(metrics_path)

print("\nFINAL CHECKS")

assert len(combined_predictions) == len(CLIENTS) * EXPECTED_OBSERVATIONS
assert combined_predictions.groupby("client").size().eq(
    EXPECTED_OBSERVATIONS
).all()

assert not combined_predictions.duplicated(
    subset=["client", "timestamp"]
).any()

print("PASS: All five clients have 720 final-test predictions.")
print("PASS: No duplicate client timestamps.")
print("PASS: All forecasts were generated successfully.")

print("\nChronos-2 final evaluation completed.")
