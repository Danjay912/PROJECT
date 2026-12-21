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

