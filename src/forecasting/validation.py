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

