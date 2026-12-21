from typing import TypedDict

import numpy as np


class ForecastMetrics(TypedDict):
    MAE: float
    RMSE: float


def forecast_metrics(actual: np.ndarray, prediction: np.ndarray) -> ForecastMetrics:
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)

    if actual.shape != prediction.shape:
        raise ValueError(
            f"actual and prediction shapes must match; "
            f"got {actual.shape} and {prediction.shape}"
        )

    errors = actual - prediction
    return {
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(np.square(errors)))),
    }

