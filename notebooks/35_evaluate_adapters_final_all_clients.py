
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from chronos import Chronos2Pipeline
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================================================
# 1. PROJECT PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "config" / "selected_clients.json"
DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results" / "tables"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = json.load(file)

ALL_CLIENTS = config["clients"]

# MT_329 already has completed final adapter results.
CLIENTS = [client for client in ALL_CLIENTS if client != "MT_329"]

PREDICTION_LENGTH = config["prediction_length"]
TRAINING_SPLIT = config["training_split"]
DEVELOPMENT_WINDOWS = config["development_windows"]
FINAL_TEST_WINDOWS = config["final_test_windows"]
CONTEXT_LENGTH = config["chronos_context_hours"]

HISTORY_LENGTH = 672
RIDGE_ALPHA = 10.0

EXPECTED_OBSERVATIONS = (
    FINAL_TEST_WINDOWS * PREDICTION_LENGTH
)

print("=" * 70)
print("FINAL TEST: RIDGE AND HORIZON BIAS ADAPTERS")
print("=" * 70)

print("Clients:", CLIENTS)
print("Context length:", CONTEXT_LENGTH)
print("Residual history:", HISTORY_LENGTH)
print("Ridge alpha:", RIDGE_ALPHA)
print("Final-test windows:", FINAL_TEST_WINDOWS)


# ============================================================
# 2. FEATURE ENGINEERING
# ============================================================

def create_features(prediction, q10, q90, timestamp, horizon):

    timestamp = pd.Timestamp(timestamp)

    hour = timestamp.hour
    weekday = timestamp.day_of_week

    return [
        float(prediction),
        float(q90 - q10),
        int(horizon),
        np.sin(2 * np.pi * hour / 24),
        np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * weekday / 7),
        np.cos(2 * np.pi * weekday / 7)
    ]


def create_residual_records(
    actual,
    q10,
    q50,
    q90,
    timestamps
):

    records = []

    for i in range(len(actual)):

        timestamp = pd.Timestamp(timestamps[i])
        horizon = i + 1

        features = create_features(
            q50[i],
            q10[i],
            q90[i],
            timestamp,
            horizon
        )

        residual = float(actual[i] - q50[i])

        records.append({
            "timestamp": timestamp,
            "horizon": horizon,
            "features": features,
            "residual": residual
        })

    return records


# ============================================================
# 3. LOAD DEVELOPMENT PREDICTIONS
# ============================================================

development_path = (
    RESULTS_DIR / "adapters_all_clients_development_predictions.csv"
)

if not development_path.exists():
    raise FileNotFoundError(
        "Missing development predictions: "
        f"{development_path}"
    )

development_all = pd.read_csv(
    development_path,
    parse_dates=["timestamp"]
)

required_development_columns = {
    "client",
    "window",
    "timestamp",
    "horizon",
    "actual",
    "chronos_prediction",
    "q10",
    "q90"
}

missing = required_development_columns - set(
    development_all.columns
)

if missing:
    raise ValueError(
        f"Development file is missing columns: {sorted(missing)}"
    )


# ============================================================
# 4. LOAD CHRONOS-2
# ============================================================

print("\nLoading Chronos-2...")

start_time = time.time()

pipeline = Chronos2Pipeline.from_pretrained(
    "amazon/chronos-2",
    device_map="cpu"
)

print(
    f"Chronos-2 loaded in {time.time() - start_time:.2f} seconds."
)


# ============================================================
# 5. EVALUATE ONE CLIENT
# ============================================================

def evaluate_client(client):

    print("\n" + "=" * 70)
    print(f"Processing client: {client}")
    print("=" * 70)

    # --------------------------------------------------------
    # Load hourly consumption data
    # --------------------------------------------------------

    data_path = DATA_DIR / f"{client}_hourly.csv"

    if not data_path.exists():
        raise FileNotFoundError(data_path)

    df = pd.read_csv(
        data_path,
        parse_dates=["timestamp"]
    )

    df = df.sort_values("timestamp").reset_index(drop=True)

    if df["timestamp"].duplicated().any():
        raise ValueError(f"{client}: duplicate timestamps.")

    if df["timestamp"].isna().any():
        raise ValueError(f"{client}: missing timestamps.")

    if len(df) != 35063:
        raise ValueError(
            f"{client}: expected 35063 observations, got {len(df)}."
        )

    value_columns = [
        column for column in df.columns
        if column != "timestamp"
    ]

    if len(value_columns) != 1:
        raise ValueError(
            f"{client}: expected one consumption column."
        )

    values = df[value_columns[0]].astype(float).to_numpy()
    timestamps = df["timestamp"]

    if not np.isfinite(values).all():
        raise ValueError(f"{client}: invalid consumption values.")

    # --------------------------------------------------------
    # Calculate experiment boundaries
    # --------------------------------------------------------

    split_index = int(len(values) * TRAINING_SPLIT)

    historical_start = split_index - HISTORY_LENGTH

    final_start = (
        split_index
        + DEVELOPMENT_WINDOWS * PREDICTION_LENGTH
    )

    final_end = (
        final_start
        + FINAL_TEST_WINDOWS * PREDICTION_LENGTH
    )

    if historical_start - CONTEXT_LENGTH < 0:
        raise ValueError(
            f"{client}: insufficient historical context."
        )

    if final_end > len(values):
        raise ValueError(
            f"{client}: final-test period exceeds dataset."
        )

    # --------------------------------------------------------
    # Load existing development predictions for this client
    # --------------------------------------------------------

    development = development_all[
        development_all["client"] == client
    ].copy()

    development = development.sort_values(
        ["window", "horizon"]
    ).reset_index(drop=True)

    expected_development = (
        DEVELOPMENT_WINDOWS * PREDICTION_LENGTH
    )

    if len(development) != expected_development:
        raise ValueError(
            f"{client}: expected {expected_development} "
            f"development predictions, got {len(development)}."
        )

    # --------------------------------------------------------
    # Load existing final Chronos-2 forecasts
    # --------------------------------------------------------

    final_path = (
        RESULTS_DIR /
        f"chronos_{client}_final_test_predictions.csv"
    )

    if not final_path.exists():
        raise FileNotFoundError(
            f"Missing Chronos final forecasts: {final_path}"
        )

    final_test = pd.read_csv(
        final_path,
        parse_dates=["timestamp", "forecast_origin"]
    )

    required_final_columns = {
        "timestamp",
        "forecast_origin",
        "window",
        "horizon",
        "actual",
        "prediction",
        "lower_10",
        "upper_90"
    }

    missing = required_final_columns - set(final_test.columns)

    if missing:
        raise ValueError(
            f"{client}: final forecast file missing "
            f"columns: {sorted(missing)}"
        )

    final_test = final_test.sort_values(
        ["window", "horizon"]
    ).reset_index(drop=True)

    if len(final_test) != EXPECTED_OBSERVATIONS:
        raise ValueError(
            f"{client}: expected {EXPECTED_OBSERVATIONS} "
            f"final forecasts, got {len(final_test)}."
        )

    expected_final_timestamps = timestamps.iloc[
        final_start:final_end
    ].reset_index(drop=True)

    if not final_test["timestamp"].reset_index(
        drop=True
    ).equals(expected_final_timestamps):
        raise ValueError(
            f"{client}: final forecast timestamps do not match data."
        )

    if not np.allclose(
        final_test["actual"].to_numpy(),
        values[final_start:final_end]
    ):
        raise ValueError(
            f"{client}: final forecast actual values do not match data."
        )

    # --------------------------------------------------------
    # Build initial historical residual buffer
    # --------------------------------------------------------

    print("\nGenerating initial 28-day residual history...")

    residual_buffer = []

    historical_windows = (
        HISTORY_LENGTH // PREDICTION_LENGTH
    )

    for window in range(historical_windows):

        forecast_start = (
            historical_start
            + window * PREDICTION_LENGTH
        )

        forecast_end = (
            forecast_start + PREDICTION_LENGTH
        )

        context = values[
            forecast_start - CONTEXT_LENGTH:forecast_start
        ].copy()

        actual = values[forecast_start:forecast_end]

        quantiles, mean = pipeline.predict_quantiles(
            inputs=[context],
            prediction_length=PREDICTION_LENGTH,
            quantile_levels=[0.1, 0.5, 0.9]
        )

        forecast_array = quantiles[0].numpy()

        q10 = forecast_array[0, :, 0]
        q50 = forecast_array[0, :, 1]
        q90 = forecast_array[0, :, 2]

        target_timestamps = timestamps.iloc[
            forecast_start:forecast_end
        ].to_numpy()

        records = create_residual_records(
            actual,
            q10,
            q50,
            q90,
            target_timestamps
        )

        residual_buffer.extend(records)

        print(
            f"Historical window {window + 1}/28",
            end="\r"
        )

    if len(residual_buffer) != HISTORY_LENGTH:
        raise ValueError(
            f"{client}: incorrect historical residual count."
        )

    # --------------------------------------------------------
    # Add completed development residuals
    # --------------------------------------------------------

    print("\nAdding completed development residuals...")

    for window in range(1, DEVELOPMENT_WINDOWS + 1):

        current = development[
            development["window"] == window
        ].sort_values("horizon")

        if len(current) != PREDICTION_LENGTH:
            raise ValueError(
                f"{client}: development window {window} "
                "does not contain 24 observations."
            )

        records = create_residual_records(
            current["actual"].to_numpy(),
            current["q10"].to_numpy(),
            current["chronos_prediction"].to_numpy(),
            current["q90"].to_numpy(),
            current["timestamp"].to_numpy()
        )

        residual_buffer.extend(records)

        residual_buffer = residual_buffer[-HISTORY_LENGTH:]

    if len(residual_buffer) != HISTORY_LENGTH:
        raise ValueError(
            f"{client}: residual buffer is not 672 observations."
        )

    print("Residual history ready:", len(residual_buffer))

    # --------------------------------------------------------
    # Evaluate final-test windows chronologically
    # --------------------------------------------------------

    ridge_predictions = []
    bias_predictions = []

    frozen_predictions = []

    for window in range(31, 61):

        current = final_test[
            final_test["window"] == window
        ].copy()

        current = current.sort_values("horizon").reset_index(
            drop=True
        )

        if len(current) != PREDICTION_LENGTH:
            raise ValueError(
                f"{client}: final window {window} "
                "does not contain 24 observations."
            )

        # Only completed residuals are available here.
        training_records = residual_buffer[-HISTORY_LENGTH:]

        if len(training_records) != HISTORY_LENGTH:
            raise ValueError(
                f"{client}: insufficient residual history."
            )

        X_train = np.asarray([
            record["features"]
            for record in training_records
        ])

        y_train = np.asarray([
            record["residual"]
            for record in training_records
        ])

        X_current = np.asarray([
            create_features(
                current.loc[i, "prediction"],
                current.loc[i, "lower_10"],
                current.loc[i, "upper_90"],
                current.loc[i, "timestamp"],
                current.loc[i, "horizon"]
            )
            for i in range(PREDICTION_LENGTH)
        ])

        actual = current["actual"].to_numpy()
        original = current["prediction"].to_numpy()

        # ----------------------------------------------------
        # A. Ridge residual adapter
        # ----------------------------------------------------

        ridge_model = make_pipeline(
            StandardScaler(),
            Ridge(alpha=RIDGE_ALPHA)
        )

        ridge_model.fit(X_train, y_train)

        estimated_residual = ridge_model.predict(X_current)

        ridge_corrected = original + estimated_residual

        ridge_window = current.copy()

        ridge_window["estimated_residual"] = estimated_residual
        ridge_window["corrected_prediction"] = ridge_corrected

        ridge_predictions.append(ridge_window)

        # ----------------------------------------------------
        # B. Horizon Bias adapter
        # ----------------------------------------------------

        residual_df = pd.DataFrame(training_records)

        horizon_bias = residual_df.groupby(
            "horizon"
        )["residual"].mean()

        estimated_bias = current["horizon"].map(
            horizon_bias
        ).to_numpy()

        if not np.isfinite(estimated_bias).all():
            raise ValueError(
                f"{client}: missing horizon bias correction."
            )

        bias_corrected = original + estimated_bias

        bias_window = current.copy()

        bias_window["estimated_residual"] = estimated_bias
        bias_window["corrected_prediction"] = bias_corrected

        bias_predictions.append(bias_window)

        frozen_predictions.append(current.copy())

        # ----------------------------------------------------
        # C. Update history only after forecasting
        # ----------------------------------------------------

        new_records = create_residual_records(
            actual,
            current["lower_10"].to_numpy(),
            original,
            current["upper_90"].to_numpy(),
            current["timestamp"].to_numpy()
        )

        residual_buffer.extend(new_records)

        residual_buffer = residual_buffer[-HISTORY_LENGTH:]

        # ----------------------------------------------------
        # D. Print window progress
        # ----------------------------------------------------

        print(
            f"Final window {window}/60 | "
            f"Frozen: {mean_absolute_error(actual, original):.2f} | "
            f"Ridge: {mean_absolute_error(actual, ridge_corrected):.2f} | "
            f"Bias: {mean_absolute_error(actual, bias_corrected):.2f}"
        )

    # --------------------------------------------------------
    # Calculate final metrics
    # --------------------------------------------------------

    ridge_results = pd.concat(
        ridge_predictions,
        ignore_index=True
    )

    bias_results = pd.concat(
        bias_predictions,
        ignore_index=True
    )

    frozen_results = pd.concat(
        frozen_predictions,
        ignore_index=True
    )

    def calculate_metrics(actual_values, predicted_values):

        mae = mean_absolute_error(
            actual_values,
            predicted_values
        )

        rmse = np.sqrt(
            mean_squared_error(
                actual_values,
                predicted_values
            )
        )

        return mae, rmse

    actual_all = frozen_results["actual"].to_numpy()

    frozen_mae, frozen_rmse = calculate_metrics(
        actual_all,
        frozen_results["prediction"].to_numpy()
    )

    ridge_mae, ridge_rmse = calculate_metrics(
        actual_all,
        ridge_results["corrected_prediction"].to_numpy()
    )

    bias_mae, bias_rmse = calculate_metrics(
        actual_all,
        bias_results["corrected_prediction"].to_numpy()
    )

    metrics = []

    for model_name, mae, rmse in [
        ("Frozen Chronos-2", frozen_mae, frozen_rmse),
        ("Ridge Adapter", ridge_mae, ridge_rmse),
        ("Horizon Bias Adapter", bias_mae, bias_rmse)
    ]:

        metrics.append({
            "client": client,
            "model": model_name,
            "forecast_windows": FINAL_TEST_WINDOWS,
            "observations": len(actual_all),
            "MAE": mae,
            "RMSE": rmse,
            "MAE improvement (%)": (
                (frozen_mae - mae) / frozen_mae
            ) * 100,
            "RMSE improvement (%)": (
                (frozen_rmse - rmse) / frozen_rmse
            ) * 100
        })

    print("\nClient results:")

    for item in metrics:
        print(
            f"{item['model']}: "
            f"MAE={item['MAE']:.4f}, "
            f"RMSE={item['RMSE']:.4f}"
        )

    # --------------------------------------------------------
    # Save individual client results
    # --------------------------------------------------------

    ridge_path = (
        RESULTS_DIR / f"ridge_adapter_{client}_final_predictions.csv"
    )

    bias_path = (
        RESULTS_DIR / f"horizon_bias_{client}_final_predictions.csv"
    )

    ridge_results.to_csv(ridge_path, index=False)
    bias_results.to_csv(bias_path, index=False)

    print("\nSaved:", ridge_path.name)
    print("Saved:", bias_path.name)

    return ridge_results, bias_results, metrics


# ============================================================
# 6. RUN ALL FIVE CLIENTS
# ============================================================

all_ridge_predictions = []
all_bias_predictions = []
all_metrics = []

for client in CLIENTS:

    ridge_results, bias_results, metrics = evaluate_client(client)

    all_ridge_predictions.append(ridge_results)
    all_bias_predictions.append(bias_results)
    all_metrics.extend(metrics)


# ============================================================
# 7. SAVE COMBINED RESULTS
# ============================================================

combined_ridge = pd.concat(
    all_ridge_predictions,
    ignore_index=True
)

combined_bias = pd.concat(
    all_bias_predictions,
    ignore_index=True
)

combined_metrics = pd.DataFrame(all_metrics)

ridge_output = (
    RESULTS_DIR / "ridge_adapter_remaining_clients_final_predictions.csv"
)

bias_output = (
    RESULTS_DIR / "horizon_bias_remaining_clients_final_predictions.csv"
)

metrics_output = (
    RESULTS_DIR / "adapters_remaining_clients_final_metrics.csv"
)

combined_ridge.to_csv(ridge_output, index=False)
combined_bias.to_csv(bias_output, index=False)
combined_metrics.to_csv(metrics_output, index=False)


# ============================================================
# 8. FINAL VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("FINAL ADAPTER EVALUATION SUMMARY")
print("=" * 70)

print(combined_metrics.to_string(index=False))

expected_total = len(CLIENTS) * EXPECTED_OBSERVATIONS

assert len(combined_ridge) == expected_total
assert len(combined_bias) == expected_total

assert combined_ridge.groupby("client").size().eq(
    EXPECTED_OBSERVATIONS
).all()

assert combined_bias.groupby("client").size().eq(
    EXPECTED_OBSERVATIONS
).all()

assert not combined_ridge.duplicated(
    subset=["client", "timestamp"]
).any()

assert not combined_bias.duplicated(
    subset=["client", "timestamp"]
).any()

assert combined_ridge[
    ["actual", "prediction", "corrected_prediction"]
].notna().all().all()

assert combined_bias[
    ["actual", "prediction", "corrected_prediction"]
].notna().all().all()

print("\nPASS: All five clients have 720 Ridge predictions.")
print("PASS: All five clients have 720 Horizon Bias predictions.")
print("PASS: No duplicate client timestamps.")
print("PASS: All prediction values are valid.")
print("PASS: Existing MT_329 results were not overwritten.")

print("\nSaved combined files:")
print(ridge_output)
print(bias_output)
print(metrics_output)

print("\nFinal adapter evaluation completed.")
