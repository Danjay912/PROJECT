import numpy as np
import pandas as pd


def validate_aligned_actuals(
    frame: pd.DataFrame,
    actual_columns: list[str],
    reference_column: str,
    client: str,
) -> None:
    reference = frame[reference_column].to_numpy()

    for column in actual_columns:
        if column == reference_column:
            continue

        comparison = frame[column].to_numpy()
        # Prediction files are exported from different CSV pipelines and
        # can differ at the precision of their stored decimal values.
        matches = np.isclose(reference, comparison, rtol=1e-7, atol=1e-3)

        if matches.all():
            continue

        mismatches = frame.loc[
            ~matches,
            ["timestamp", reference_column, column, "window_chronos"],
        ].copy()
        mismatches["absolute_difference"] = np.abs(
            mismatches[reference_column] - mismatches[column]
        )

        print(f"\nACTUAL VALUE MISMATCH: {client}")
        print(f"Comparing {reference_column} with: {column}")
        print(f"Number of mismatches: {(~matches).sum()}")
        print("\nFirst 10 mismatches:")
        print(mismatches.head(10).to_string(index=False))

        raise ValueError(
            f"{client}: actual values do not match in {column}."
        )


def validate_prediction_completeness(
    frame: pd.DataFrame,
    expected_rows: int,
    prediction_length: int,
    expected_windows: int,
    window_column: str = "window",
    timestamp_column: str = "timestamp",
    actual_column: str = "actual",
    prediction_columns: list[str] | None = None,
) -> None:
    required = {timestamp_column, actual_column, window_column}
    if prediction_columns:
        required.update(prediction_columns)

    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if len(frame) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} rows, found {len(frame)}"
        )
    if frame[timestamp_column].isna().any():
        raise ValueError("Missing timestamps")

    timestamps = pd.to_datetime(frame[timestamp_column], errors="coerce")
    if timestamps.isna().any():
        raise ValueError("Invalid timestamps")

    duplicate_columns = [timestamp_column]
    if "client" in frame.columns:
        duplicate_columns.insert(0, "client")
    if frame.duplicated(duplicate_columns).any():
        raise ValueError("Duplicate timestamp records")

    for column in [actual_column, *(prediction_columns or [])]:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy()
        if not np.isfinite(values).all():
            raise ValueError(f"Invalid or missing values in {column}")

    window_sizes = frame.groupby(window_column).size()
    if len(window_sizes) != expected_windows:
        raise ValueError(
            f"Expected {expected_windows} windows, found {len(window_sizes)}"
        )
    if not (window_sizes == prediction_length).all():
        raise ValueError(
            f"Each window must contain {prediction_length} rows"
        )

