from typing import Any

import numpy as np


def load_chronos_pipeline(model_name: str = "amazon/chronos-2", device_map: str = "cpu") -> Any:
    from chronos import Chronos2Pipeline

    return Chronos2Pipeline.from_pretrained(
        model_name,
        device_map=device_map,
    )


def forecast_quantiles(
    pipeline: Any,
    context: np.ndarray,
    prediction_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    quantiles, _ = pipeline.predict_quantiles(
        inputs=[context],
        prediction_length=prediction_length,
        quantile_levels=[0.1, 0.5, 0.9],
    )
    forecast_array = quantiles[0].numpy()

    return (
        forecast_array[0, :, 0],
        forecast_array[0, :, 1],
        forecast_array[0, :, 2],
    )
