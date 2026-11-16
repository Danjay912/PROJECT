
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# =====================================================
# 1. LOAD DATA
# =====================================================

file_path = Path("data/processed/MT_329_hourly.csv")

df = pd.read_csv(
    file_path,
    index_col=0,
    parse_dates=True
)

consumption = df["consumption"].astype(float)

# =====================================================
# 2. DEFINE TRAINING AND TESTING PERIODS
# =====================================================

split_index = int(len(consumption) * 0.8)

train = consumption.iloc[:split_index]
test = consumption.iloc[split_index:]

forecast_horizon = 24
minimum_history = 168  # One week of historical readings

print("===== DATA SPLIT =====")
print("Training readings:", len(train))
print("Testing readings:", len(test))
print("Training ends:", train.index[-1])
print("Testing starts:", test.index[0])

# =====================================================
# 3. CREATE FORECASTING FEATURES
# =====================================================

def create_features(series, origin, horizon):

    # The forecast starts at origin.
    # Only observations before origin are used.

    history = series.iloc[:origin]

    target_time = series.index[origin + horizon - 1]

    features = {
        "lag_1": history.iloc[-1],
        "lag_24": history.iloc[-24],
        "lag_48": history.iloc[-48],
        "lag_168": history.iloc[-168],
        "mean_24": history.iloc[-24:].mean(),
        "mean_168": history.iloc[-168:].mean(),
        "std_24": history.iloc[-24:].std(),
        "hour": target_time.hour,
        "day_of_week": target_time.day_of_week,
        "horizon": horizon
    }

    return features


# =====================================================
# 4. TRAIN 24 FORECASTING MODELS
# =====================================================

models = {}

print("\n===== TRAINING MODELS =====")

for horizon in range(1, forecast_horizon + 1):

    X_train = []
    y_train = []

    # Each training example uses only past observations.
    # Its target must remain inside the training period.

    for origin in range(minimum_history, split_index - horizon + 1):

        features = create_features(
            consumption,
            origin,
            horizon
        )

        target = consumption.iloc[origin + horizon - 1]

        X_train.append(features)
        y_train.append(target)

    X_train = pd.DataFrame(X_train)
    y_train = np.array(y_train)

    model = HistGradientBoostingRegressor(
        max_iter=100,
        learning_rate=0.1,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=42
    )

    model.fit(X_train, y_train)

    models[horizon] = model

    if horizon % 6 == 0:
        print("Trained model for forecast hour:", horizon)


# =====================================================
# 5. GENERATE DAILY ROLLING FORECASTS
# =====================================================

predictions = []
actual_values = []
forecast_dates = []

print("\n===== GENERATING FORECASTS =====")

for origin in range(
    split_index,
    len(consumption) - forecast_horizon + 1,
    forecast_horizon
):

    for horizon in range(1, forecast_horizon + 1):

        features = create_features(
            consumption,
            origin,
            horizon
        )

        X = pd.DataFrame([features])

        prediction = models[horizon].predict(X)[0]

        target_index = origin + horizon - 1

        predictions.append(prediction)
        actual_values.append(consumption.iloc[target_index])
        forecast_dates.append(consumption.index[target_index])


# =====================================================
# 6. EVALUATE MODEL
# =====================================================

mae = mean_absolute_error(actual_values, predictions)

rmse = np.sqrt(
    mean_squared_error(actual_values, predictions)
)

print("\n===== GRADIENT BOOSTING RESULTS =====")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("Number of predictions:", len(predictions))


# =====================================================
# 7. SAVE RESULTS
# =====================================================

results = pd.DataFrame({
    "actual": actual_values,
    "predicted": predictions
}, index=forecast_dates)

output_path = Path(
    "results/tables/gradient_boosting_results.csv"
)

output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

results.to_csv(output_path)

print("\nResults saved to:", output_path)
print("Gradient Boosting evaluation completed successfully!")
