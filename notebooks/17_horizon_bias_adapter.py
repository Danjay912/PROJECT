
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error

# --------------------------------------------------
# 1. Load historical and test residuals
# --------------------------------------------------

historical = pd.read_csv(
    "results/tables/chronos_historical_residuals.csv"
)

test = pd.read_csv(
    "results/tables/chronos_test_forecasts_for_adapter.csv"
)

historical["timestamp"] = pd.to_datetime(
    historical["timestamp"]
)

test["timestamp"] = pd.to_datetime(
    test["timestamp"]
)

history_budget = 28 * 24

all_predictions = []

number_of_windows = test["window"].nunique()

# --------------------------------------------------
# 2. Rolling horizon-specific bias correction
# --------------------------------------------------

for window in range(1, number_of_windows + 1):

    current_test = test[
        test["window"] == window
    ].copy()

    current_test = current_test.sort_values(
        "horizon"
    )

    previous_test = test[
        test["window"] < window
    ].copy()

    # Only completed forecast errors are available.
    available_history = pd.concat(
        [historical, previous_test],
        ignore_index=True
    )

    available_history = available_history.sort_values(
        "timestamp"
    )

    # Keep the latest 28 days.
    training_data = available_history.tail(
        history_budget
    )

    # Calculate historical mean residual for each horizon.
    horizon_bias = training_data.groupby(
        "horizon"
    )["residual"].mean()

    # Apply the horizon-specific correction.
    current_test["estimated_residual"] = (
        current_test["horizon"].map(horizon_bias)
    )

    current_test["corrected_prediction"] = (
        current_test["prediction"]
        + current_test["estimated_residual"]
    )

    all_predictions.append(current_test)

    actual = current_test["actual"].to_numpy()

    original = current_test["prediction"].to_numpy()

    corrected = current_test[
        "corrected_prediction"
    ].to_numpy()

    original_mae = mean_absolute_error(
        actual,
        original
    )

    corrected_mae = mean_absolute_error(
        actual,
        corrected
    )

    print(
        f"Window {window}/{number_of_windows} | "
        f"Original MAE: {original_mae:.2f} | "
        f"Bias-adapted MAE: {corrected_mae:.2f}"
    )

# --------------------------------------------------
# 3. Combine predictions
# --------------------------------------------------

results = pd.concat(
    all_predictions,
    ignore_index=True
)

actual = results["actual"].to_numpy()

original = results["prediction"].to_numpy()

corrected = results[
    "corrected_prediction"
].to_numpy()

original_mae = mean_absolute_error(
    actual,
    original
)

original_rmse = np.sqrt(
    mean_squared_error(
        actual,
        original
    )
)

adapted_mae = mean_absolute_error(
    actual,
    corrected
)

adapted_rmse = np.sqrt(
    mean_squared_error(
        actual,
        corrected
    )
)

mae_improvement = (
    (original_mae - adapted_mae)
    / original_mae
) * 100

rmse_improvement = (
    (original_rmse - adapted_rmse)
    / original_rmse
) * 100

# --------------------------------------------------
# 4. Display results
# --------------------------------------------------

print("\n===================================")
print("HORIZON-BIAS ADAPTER RESULTS")
print("===================================")

print("Observations:", len(results))

print("\nFrozen Chronos-2:")
print("MAE:", round(original_mae, 4))
print("RMSE:", round(original_rmse, 4))

print("\nHorizon-bias adapter:")
print("MAE:", round(adapted_mae, 4))
print("RMSE:", round(adapted_rmse, 4))

print("\nImprovement:")
print("MAE:", round(mae_improvement, 2), "%")
print("RMSE:", round(rmse_improvement, 2), "%")

# --------------------------------------------------
# 5. Save results
# --------------------------------------------------

results.to_csv(
    "results/tables/chronos_horizon_bias_predictions.csv",
    index=False
)

metrics = pd.DataFrame([
    {
        "model": "Chronos-2 Frozen",
        "MAE": original_mae,
        "RMSE": original_rmse
    },
    {
        "model": "Chronos-2 + Horizon Bias Adapter",
        "MAE": adapted_mae,
        "RMSE": adapted_rmse
    }
])

metrics.to_csv(
    "results/tables/chronos_horizon_bias_metrics.csv",
    index=False
)

print("\nResults saved successfully!")
