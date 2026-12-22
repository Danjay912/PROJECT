import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


def baseline_features(values, timestamps, origin, horizon):
    history = values[:origin]
    if len(history) < 168:
        raise ValueError("At least 168 historical observations are required")

    target_timestamp = pd.Timestamp(timestamps.iloc[origin + horizon - 1])
    return [
        history[-1],
        history[-24],
        history[-48],
        history[-168],
        float(np.mean(history[-24:])),
        float(np.mean(history[-168:])),
        float(np.std(history[-168:])),
        target_timestamp.hour,
        target_timestamp.day_of_week,
        horizon,
    ]


def train_gradient_boosting(values, timestamps, split_index, horizon_count):
    training_origins = range(168, split_index - horizon_count + 1)
    models = []

    for horizon in range(1, horizon_count + 1):
        rows = [
            baseline_features(values, timestamps, origin, horizon)
            for origin in training_origins
        ]
        targets = [
            values[origin + horizon - 1]
            for origin in training_origins
        ]
        model = HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.08,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=42,
        )
        model.fit(np.asarray(rows), np.asarray(targets))
        models.append(model)

    return models
