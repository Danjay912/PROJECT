from collections import deque
from collections.abc import Iterable
from typing import TypeVar

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


T = TypeVar("T")


class ResidualBuffer:
    """Fixed-size buffer for residual records that are already completed."""

    def __init__(self, max_records: int):
        if max_records <= 0:
            raise ValueError("max_records must be positive")
        self.max_records = max_records
        self._records: deque[T] = deque(maxlen=max_records)

    def add_completed(self, records: Iterable[T]) -> None:
        for record in records:
            self._records.append(record)

    def snapshot(self) -> list[T]:
        return list(self._records)

    def __len__(self) -> int:
        return len(self._records)


def create_adapter_features(prediction, lower, upper, timestamp, horizon):
    timestamp = pd.Timestamp(timestamp)
    hour = timestamp.hour
    weekday = timestamp.day_of_week

    return [
        float(prediction),
        float(upper - lower),
        int(horizon),
        float(np.sin(2 * np.pi * hour / 24)),
        float(np.cos(2 * np.pi * hour / 24)),
        float(np.sin(2 * np.pi * weekday / 7)),
        float(np.cos(2 * np.pi * weekday / 7)),
    ]


def create_residual_records(actual, lower, prediction, upper, timestamps):
    records = []

    for index, timestamp in enumerate(timestamps):
        horizon = (index % 24) + 1
        records.append({
            "timestamp": pd.Timestamp(timestamp),
            "horizon": horizon,
            "features": create_adapter_features(
                prediction[index],
                lower[index],
                upper[index],
                timestamp,
                horizon,
            ),
            "residual": float(actual[index] - prediction[index]),
        })

    return records


def snapshot_before_completed_window(buffer: ResidualBuffer):
    return buffer.snapshot()


def add_completed_window(buffer: ResidualBuffer, records: Iterable[T]) -> None:
    buffer.add_completed(records)


def fit_ridge_correction(training_records, current_features, ridge_alpha=10.0):
    features = np.asarray([record["features"] for record in training_records])
    residuals = np.asarray([record["residual"] for record in training_records])

    model = make_pipeline(
        StandardScaler(),
        Ridge(alpha=ridge_alpha),
    )
    model.fit(features, residuals)
    return model.predict(np.asarray(current_features))


def fit_horizon_bias_correction(training_records):
    frame = pd.DataFrame(training_records)
    return frame.groupby("horizon")["residual"].mean()

