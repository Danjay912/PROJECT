
import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

# --------------------------------------------------
# 1. Load historical residuals and test forecasts
# --------------------------------------------------

historical = pd.read_csv(
    "results/tables/chronos_historical_residuals.csv"
)

test = pd.read_csv(
    "results/tables/chronos_test_forecasts_for_adapter.csv"
)

historical["timestamp"] = pd.to_datetime(historical["timestamp"])
test["timestamp"] = pd.to_datetime(test["timestamp"])

print("Historical residual observations:", len(historical))
print("Test forecast observations:", len(test))

# --------------------------------------------------
# 2. Feature engineering
# --------------------------------------------------

def create_features(data):

    features = pd.DataFrame(index=data.index)

    timestamp = data["timestamp"]

    # Chronos forecast level
    features["prediction"] = data["prediction"]

    # Forecast uncertainty
    features["interval_width"] = (
        data["upper_90"] - data["lower_10"]
    )

    # Forecast horizon
    features["horizon"] = data["horizon"]

    # Time of day, represented cyclically
    features["hour_sin"] = np.sin(
        2 * np.pi * timestamp.dt.hour / 24
    )

    features["hour_cos"] = np.cos(
        2 * np.pi * timestamp.dt.hour / 24
    )

    # Day of week, represented cyclically
    features["weekday_sin"] = np.sin(
        2 * np.pi * timestamp.dt.day_of_week / 7
    )

    features["weekday_cos"] = np.cos(
        2 * np.pi * timestamp.dt.day_of_week / 7
    )

    return features


# --------------------------------------------------
# 3. Configure the adapter
# --------------------------------------------------

history_budget = 28 * 24

adapter = make_pipeline(
    StandardScaler(),
    Ridge(alpha=10.0)
)

all_predictions = []

print("\nStarting rolling residual adaptation...")

# --------------------------------------------------
# 4. Evaluate each test window chronologically
# --------------------------------------------------

number_of_windows = test["window"].nunique()

for window in range(1, number_of_windows + 1):

    # Select the current 24-hour test window
    current_test = test[
        test["window"] == window
    ].copy()

    current_test = current_test.sort_values(
        "timestamp"
    )

    # Historical residuals are always available.
    # Earlier test residuals become available only
    # after their corresponding forecast windows finish.
    previous_test = test[
        test["window"] < window
    ].copy()

    available_history = pd.concat(
        [historical, previous_test],
        ignore_index=True
    )

    available_history = available_history.sort_values(
        "timestamp"
    )

    # Keep only the latest four weeks of completed errors.
    training_data = available_history.tail(
        history_budget
    ).copy()

    if len(training_data) < history_budget:
        raise ValueError(
            "Not enough historical residuals for adaptation."
        )

    # Build training features and residual targets.
    X_train = create_features(training_data)
    y_train = training_data["residual"].to_numpy()

    # Build features for the current forecast.
    X_test = create_features(current_test)

    # Train the adapter using only available residuals.
    adapter.fit(X_train, y_train)

    # Estimate the residual for each forecast hour.
    estimated_residual = adapter.predict(X_test)

    # Apply the learned correction.
    corrected_prediction = (
        current_test["prediction"].to_numpy()
        + estimated_residual
    )

    current_test["estimated_residual"] = estimated_residual

    current_test["corrected_prediction"] = (
        corrected_prediction
    )

    current_test["adapter_training_observations"] = (
        len(training_data)
    )

    all_predictions.append(current_test)

    # Evaluate the current window.
    actual = current_test["actual"].to_numpy()

    original = current_test["prediction"].to_numpy()

    corrected = corrected_prediction

    original_mae = mean_absolute_error(actual, original)

    corrected_mae = mean_absolute_error(actual, corrected)

    print(
        f"Window {window}/{number_of_windows} | "
        f"Original MAE: {original_mae:.2f} | "
        f"Adapted MAE: {corrected_mae:.2f}"
    )

# --------------------------------------------------
# 5. Calculate overall performance
# --------------------------------------------------

results = pd.concat(
    all_predictions,
    ignore_index=True
)

actual = results["actual"].to_numpy()

original = results["prediction"].to_numpy()

corrected = results["corrected_prediction"].to_numpy()

original_mae = mean_absolute_error(actual, original)

original_rmse = np.sqrt(
    mean_squared_error(actual, original)
)

adapted_mae = mean_absolute_error(actual, corrected)

adapted_rmse = np.sqrt(
    mean_squared_error(actual, corrected)
)

mae_improvement = (
    (original_mae - adapted_mae) / original_mae
) * 100

rmse_improvement = (
    (original_rmse - adapted_rmse) / original_rmse
) * 100

print("\n===================================")
print("RESIDUAL ADAPTER RESULTS")
print("===================================")

print("Forecast observations:", len(results))

print("\nOriginal Chronos-2:")
print("MAE:", round(original_mae, 4))
print("RMSE:", round(original_rmse, 4))

print("\nChronos-2 + Ridge Adapter:")
print("MAE:", round(adapted_mae, 4))
print("RMSE:", round(adapted_rmse, 4))

print("\nImprovement:")
print("MAE:", round(mae_improvement, 2), "%")
print("RMSE:", round(rmse_improvement, 2), "%")

# --------------------------------------------------
# 6. Save predictions and metrics
# --------------------------------------------------

results.to_csv(
    "results/tables/chronos_residual_adapter_predictions.csv",
    index=False
)

metrics = pd.DataFrame([
    {
        "model": "Chronos-2 Frozen",
        "MAE": original_mae,
        "RMSE": original_rmse
    },
    {
        "model": "Chronos-2 + Ridge Adapter",
        "MAE": adapted_mae,
        "RMSE": adapted_rmse
    }
])

metrics.to_csv(
    "results/tables/chronos_residual_adapter_metrics.csv",
    index=False
)

print("\nResults saved successfully!")
