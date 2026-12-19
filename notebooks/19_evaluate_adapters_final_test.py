
import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

# --------------------------------------------------
# 1. Load all required datasets
# --------------------------------------------------

historical = pd.read_csv(
    "results/tables/chronos_historical_residuals.csv"
)

development = pd.read_csv(
    "results/tables/chronos_test_forecasts_for_adapter.csv"
)

final_test = pd.read_csv(
    "results/tables/chronos_final_test_forecasts.csv"
)

for data in [historical, development, final_test]:
    data["timestamp"] = pd.to_datetime(data["timestamp"])

print("Historical observations:", len(historical))
print("Development observations:", len(development))
print("Final test observations:", len(final_test))

# --------------------------------------------------
# 2. Feature engineering for Ridge
# --------------------------------------------------

def create_features(data):

    features = pd.DataFrame(index=data.index)

    timestamp = data["timestamp"]

    features["prediction"] = data["prediction"]

    features["interval_width"] = (
        data["upper_90"] - data["lower_10"]
    )

    features["horizon"] = data["horizon"]

    features["hour_sin"] = np.sin(
        2 * np.pi * timestamp.dt.hour / 24
    )

    features["hour_cos"] = np.cos(
        2 * np.pi * timestamp.dt.hour / 24
    )

    features["weekday_sin"] = np.sin(
        2 * np.pi * timestamp.dt.day_of_week / 7
    )

    features["weekday_cos"] = np.cos(
        2 * np.pi * timestamp.dt.day_of_week / 7
    )

    return features


# --------------------------------------------------
# 3. Configure evaluation
# --------------------------------------------------

history_budget = 672

ridge_adapter = make_pipeline(
    StandardScaler(),
    Ridge(alpha=10.0)
)

ridge_predictions = []
bias_predictions = []

number_of_windows = final_test["window"].nunique()

print("\nStarting final adapter evaluation...")

# --------------------------------------------------
# 4. Evaluate each final test window
# --------------------------------------------------

for window in range(1, number_of_windows + 1):

    current = final_test[
        final_test["window"] == window
    ].copy()

    current = current.sort_values("horizon")

    previous_final = final_test[
        final_test["window"] < window
    ].copy()

    # Only historical, development, and completed
    # final-test residuals are available.
    available_history = pd.concat(
        [historical, development, previous_final],
        ignore_index=True
    )

    available_history = available_history.sort_values(
        "timestamp"
    )

    training_data = available_history.tail(
        history_budget
    ).copy()

    if len(training_data) != history_budget:
        raise ValueError("Insufficient adaptation history.")

    # ----------------------------------------------
    # A. Ridge residual adapter
    # ----------------------------------------------

    X_train = create_features(training_data)
    y_train = training_data["residual"].to_numpy()

    X_current = create_features(current)

    ridge_adapter.fit(X_train, y_train)

    estimated_residual = ridge_adapter.predict(X_current)

    ridge_corrected = (
        current["prediction"].to_numpy()
        + estimated_residual
    )

    ridge_window = current.copy()

    ridge_window["estimated_residual"] = estimated_residual

    ridge_window["corrected_prediction"] = ridge_corrected

    ridge_predictions.append(ridge_window)

    # ----------------------------------------------
    # B. Horizon-specific bias adapter
    # ----------------------------------------------

    horizon_bias = training_data.groupby(
        "horizon"
    )["residual"].mean()

    estimated_bias = current["horizon"].map(
        horizon_bias
    ).to_numpy()

    bias_corrected = (
        current["prediction"].to_numpy()
        + estimated_bias
    )

    bias_window = current.copy()

    bias_window["estimated_residual"] = estimated_bias

    bias_window["corrected_prediction"] = bias_corrected

    bias_predictions.append(bias_window)

    # ----------------------------------------------
    # C. Window-level results
    # ----------------------------------------------

    actual = current["actual"].to_numpy()

    original = current["prediction"].to_numpy()

    ridge_mae = mean_absolute_error(
        actual, ridge_corrected
    )

    bias_mae = mean_absolute_error(
        actual, bias_corrected
    )

    print(
        f"Final window {window}/{number_of_windows} | "
        f"Frozen: {mean_absolute_error(actual, original):.2f} | "
        f"Ridge: {ridge_mae:.2f} | "
        f"Bias: {bias_mae:.2f}"
    )

# --------------------------------------------------
# 5. Combine all predictions
# --------------------------------------------------

ridge_results = pd.concat(
    ridge_predictions,
    ignore_index=True
)

bias_results = pd.concat(
    bias_predictions,
    ignore_index=True
)

actual = final_test["actual"].to_numpy()

original = final_test["prediction"].to_numpy()

ridge_corrected = ridge_results[
    "corrected_prediction"
].to_numpy()

bias_corrected = bias_results[
    "corrected_prediction"
].to_numpy()


def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    return mae, rmse


frozen_mae, frozen_rmse = calculate_metrics(
    actual, original
)

ridge_mae, ridge_rmse = calculate_metrics(
    actual, ridge_corrected
)

bias_mae, bias_rmse = calculate_metrics(
    actual, bias_corrected
)

# --------------------------------------------------
# 6. Display comparison
# --------------------------------------------------

metrics = pd.DataFrame([
    {
        "model": "Frozen Chronos-2",
        "MAE": frozen_mae,
        "RMSE": frozen_rmse
    },
    {
        "model": "Chronos-2 + Ridge Adapter",
        "MAE": ridge_mae,
        "RMSE": ridge_rmse
    },
    {
        "model": "Chronos-2 + Horizon Bias Adapter",
        "MAE": bias_mae,
        "RMSE": bias_rmse
    }
])

metrics["MAE improvement (%)"] = (
    (frozen_mae - metrics["MAE"]) / frozen_mae
) * 100

metrics["RMSE improvement (%)"] = (
    (frozen_rmse - metrics["RMSE"]) / frozen_rmse
) * 100

print("\n===================================")
print("FINAL TEST ADAPTER COMPARISON")
print("===================================")

print(metrics.round(4).to_string(index=False))

# --------------------------------------------------
# 7. Save results
# --------------------------------------------------

ridge_results.to_csv(
    "results/tables/ridge_adapter_final_predictions.csv",
    index=False
)

bias_results.to_csv(
    "results/tables/horizon_bias_final_predictions.csv",
    index=False
)

metrics.to_csv(
    "results/tables/final_adapter_comparison.csv",
    index=False
)

print("\nFinal adapter results saved successfully!")
