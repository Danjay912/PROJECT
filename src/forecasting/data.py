from pathlib import Path

import pandas as pd


def load_hourly_client(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")

    frame = pd.read_csv(path, parse_dates=["timestamp"])
    frame = frame.sort_values("timestamp").reset_index(drop=True)

    if "consumption" not in frame.columns:
        raise ValueError(f"{path}: missing 'consumption' column")
    if frame["timestamp"].isna().any():
        raise ValueError(f"{path}: missing timestamps")
    if frame["timestamp"].duplicated().any():
        raise ValueError(f"{path}: duplicate timestamps")

    return frame


def experiment_ranges(
    observation_count: int,
    training_split: float,
    prediction_length: int,
    development_windows: int,
    final_test_windows: int,
) -> dict[str, int]:
    split_index = int(observation_count * training_split)
    development_start = split_index
    final_start = split_index + development_windows * prediction_length
    final_end = final_start + final_test_windows * prediction_length

    if final_end > observation_count:
        raise ValueError("Final-test range exceeds the available observations")

    return {
        "split_index": split_index,
        "development_start": development_start,
        "final_start": final_start,
        "final_end": final_end,
    }

