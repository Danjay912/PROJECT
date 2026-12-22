
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.forecasting.validation import validate_aligned_actuals
from src.forecasting.statistics import moving_block_resample


# ============================================================
# 1. PROJECT SETTINGS
# ============================================================

TABLES = (
    Path(os.environ["FORECAST_INPUT_TABLES"])
    if "FORECAST_INPUT_TABLES" in os.environ
    else PROJECT_ROOT / "results" / "tables"
)
OUTPUT_TABLES = (
    Path(os.environ["FORECAST_OUTPUT_TABLES"])
    if "FORECAST_OUTPUT_TABLES" in os.environ
    else PROJECT_ROOT / ".generated_bootstrap"
)
OUTPUT_TABLES.mkdir(parents=True, exist_ok=True)

CLIENTS = [
    "MT_329",
    "MT_283",
    "MT_171",
    "MT_263",
    "MT_312",
    "MT_158",
]

MODELS = [
    "seasonal_naive",
    "gradient_boosting",
    "ridge_adapter",
    "horizon_bias_adapter",
]

BLOCK_LENGTHS = [1, 3, 7]
PRIMARY_BLOCK_LENGTH = 3

N_BOOTSTRAP = 10_000
RANDOM_SEED = 42

OUTPUT_CLIENT = OUTPUT_TABLES / "paired_bootstrap_client_results.csv"
OUTPUT_OVERALL = OUTPUT_TABLES / "paired_bootstrap_overall_results.csv"


# ============================================================
# 2. LOAD AND NORMALISE PREDICTION FILES
# ============================================================

def find_file(candidates):
    for filename in candidates:
        path = TABLES / filename
        if path.exists():
            return path

    raise FileNotFoundError(
        "Could not find any of these files:\n"
        + "\n".join(candidates)
    )


def read_prediction_file(candidates):
    path = find_file(candidates)
    df = pd.read_csv(path)

    required = {"timestamp", "actual", "prediction"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{path.name} is missing columns: {sorted(missing)}"
        )

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def prepare_prediction_frame(df, prediction_column, model_name):
    if prediction_column not in df.columns:
        raise ValueError(
            f"Missing prediction column '{prediction_column}'. "
            f"Available columns: {list(df.columns)}"
        )

    result = df[["timestamp", "actual", prediction_column]].copy()

    if "window" in df.columns:
        result["window"] = df["window"].values
    else:
        raise ValueError(
            f"Missing window column for {model_name}."
        )

    result = result.rename(columns={
        "actual": f"actual_{model_name}",
        "window": f"window_{model_name}",
        prediction_column: f"{model_name}_pred",
    })

    if result["timestamp"].duplicated().any():
        raise ValueError(
            f"Duplicate timestamps found in {model_name}."
        )

    return result


def load_client_predictions(client):
    # Chronos predictions
    if client == "MT_329":
        chronos_raw = read_prediction_file([
            "chronos_final_test_forecasts.csv"
        ])
        chronos_raw["client"] = client
    else:
        chronos_raw = pd.read_csv(
            find_file([
                "chronos_remaining_clients_final_predictions.csv"
            ])
        )

    chronos_raw["timestamp"] = pd.to_datetime(
        chronos_raw["timestamp"]
    )

    if "client" not in chronos_raw.columns:
        raise ValueError(
            "The combined Chronos file has no client column."
        )

    chronos_raw = chronos_raw[
        chronos_raw["client"] == client
    ].copy()

    chronos = prepare_prediction_frame(
        chronos_raw, "prediction", "chronos"
    )

    # Baseline predictions
    if client == "MT_329":
        seasonal_raw = read_prediction_file([
            "seasonal_naive_final_predictions.csv"
        ])
        gb_raw = read_prediction_file([
            "gradient_boosting_final_predictions.csv"
        ])

        seasonal = prepare_prediction_frame(
            seasonal_raw, "prediction", "seasonal_naive"
        )
        gb = prepare_prediction_frame(
            gb_raw, "prediction", "gradient_boosting"
        )

    else:
        baseline_raw = pd.read_csv(
            find_file([
                "baselines_remaining_clients_final_predictions.csv"
            ])
        )

        baseline_raw["timestamp"] = pd.to_datetime(
            baseline_raw["timestamp"]
        )

        if "client" not in baseline_raw.columns:
            raise ValueError(
                "The combined baseline file has no client column."
            )

        baseline_raw = baseline_raw[
            baseline_raw["client"] == client
        ].copy()

        seasonal = prepare_prediction_frame(
            baseline_raw,
            "seasonal_naive_prediction",
            "seasonal_naive",
        )

        gb = prepare_prediction_frame(
            baseline_raw,
            "gradient_boosting_prediction",
            "gradient_boosting",
        )

    # Adapter predictions
    if client == "MT_329":
        ridge_raw = read_prediction_file([
            "ridge_adapter_final_predictions.csv"
        ])
        bias_raw = read_prediction_file([
            "horizon_bias_final_predictions.csv"
        ])

    else:
        ridge_raw = pd.read_csv(
            find_file([
                "ridge_adapter_remaining_clients_final_predictions.csv"
            ])
        )
        bias_raw = pd.read_csv(
            find_file([
                "horizon_bias_remaining_clients_final_predictions.csv",
                "horizon_bias_adapter_remaining_clients_final_predictions.csv",
            ])
        )

        for df in [ridge_raw, bias_raw]:
            df["timestamp"] = pd.to_datetime(df["timestamp"])

            if "client" not in df.columns:
                raise ValueError(
                    "An adapter prediction file has no client column."
                )

        ridge_raw = ridge_raw[
            ridge_raw["client"] == client
        ].copy()

        bias_raw = bias_raw[
            bias_raw["client"] == client
        ].copy()

    ridge = prepare_prediction_frame(
        ridge_raw, "corrected_prediction", "ridge_adapter"
    )

    bias = prepare_prediction_frame(
        bias_raw, "corrected_prediction", "horizon_bias_adapter"
    )

    # Merge all five models using timestamps
    frames = [chronos, seasonal, gb, ridge, bias]

    combined = frames[0]

    for frame in frames[1:]:
        combined = combined.merge(
            frame,
            on="timestamp",
            how="inner",
            validate="one_to_one",
        )

    if len(combined) != 720:
        raise ValueError(
            f"{client}: expected 720 matched rows, "
            f"but found {len(combined)}."
        )

    # Confirm that actual values and window labels agree
    actual_columns = [
        f"actual_{name}"
        for name in [
            "chronos",
            "seasonal_naive",
            "gradient_boosting",
            "ridge_adapter",
            "horizon_bias_adapter",
        ]
    ]

    window_columns = [
        f"window_{name}"
        for name in [
            "chronos",
            "seasonal_naive",
            "gradient_boosting",
            "ridge_adapter",
            "horizon_bias_adapter",
        ]
    ]

    reference_window = combined["window_chronos"].to_numpy()

    validate_aligned_actuals(
        combined,
        actual_columns,
        "actual_chronos",
        client,
    )

    for column in window_columns[1:]:
        if not np.array_equal(
            reference_window,
            combined[column].to_numpy(),
        ):
            raise ValueError(
                f"{client}: window labels do not match in {column}."
            )

    combined = combined.sort_values("timestamp").reset_index(drop=True)

    # Confirm 30 complete 24-hour windows
    window_sizes = combined.groupby("window_chronos").size()

    if len(window_sizes) != 30 or not (window_sizes == 24).all():
        raise ValueError(
            f"{client}: expected 30 windows of 24 rows each."
        )

    return combined


# ============================================================
# 3. CALCULATE DAILY ERRORS
# ============================================================

def calculate_daily_errors(combined):
    rows = []

    for window, day in combined.groupby("window_chronos", sort=True):
        actual = day["actual_chronos"].to_numpy()

        row = {
            "window": window,
            "chronos_mae": np.mean(
                np.abs(actual - day["chronos_pred"].to_numpy())
            ),
            "chronos_rmse": np.sqrt(
                np.mean((actual - day["chronos_pred"].to_numpy()) ** 2)
            ),
        }

        for model in MODELS:
            prediction = day[f"{model}_pred"].to_numpy()
            errors = actual - prediction

            row[f"{model}_mae"] = np.mean(np.abs(errors))
            row[f"{model}_rmse"] = np.sqrt(np.mean(errors ** 2))

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# 4. CIRCULAR MOVING-BLOCK BOOTSTRAP
# ============================================================

def moving_block_bootstrap(values, block_length, rng):
    return moving_block_resample(
        np.asarray(values),
        block_length,
        rng,
    )


def bootstrap_confidence_interval(
    values,
    block_length,
    rng,
):
    values = np.asarray(values)

    bootstrap_means = np.empty(N_BOOTSTRAP)

    for i in range(N_BOOTSTRAP):
        sample = moving_block_bootstrap(
            values,
            block_length,
            rng,
        )

        bootstrap_means[i] = np.mean(sample)

    lower = np.percentile(bootstrap_means, 2.5)
    upper = np.percentile(bootstrap_means, 97.5)

    return lower, upper


# ============================================================
# 5. RUN CLIENT AND OVERALL COMPARISONS
# ============================================================

def main():
    rng = np.random.default_rng(RANDOM_SEED)

    client_daily = {}

    print("\nPreparing daily paired errors...\n")

    for client in CLIENTS:
        combined = load_client_predictions(client)
        daily = calculate_daily_errors(combined)

        client_daily[client] = daily

        print(
            f"{client}: {len(daily)} complete daily windows loaded."
        )

    client_results = []
    overall_results = []

    metrics = ["mae", "rmse"]

    for metric in metrics:
        for model in MODELS:
            for block_length in BLOCK_LENGTHS:

                # Calculate each client's paired daily differences
                client_differences = {}

                for client in CLIENTS:
                    daily = client_daily[client]

                    # Positive = Chronos has lower error
                    differences = (
                        daily[f"{model}_{metric}"].to_numpy()
                        - daily[f"chronos_{metric}"].to_numpy()
                    )

                    client_differences[client] = differences

                    lower, upper = bootstrap_confidence_interval(
                        differences,
                        block_length,
                        rng,
                    )

                    client_results.append({
                        "client": client,
                        "metric": metric.upper(),
                        "comparison": f"Chronos-2 vs {model}",
                        "block_length_days": block_length,
                        "mean_difference": np.mean(differences),
                        "ci_95_lower": lower,
                        "ci_95_upper": upper,
                        "ci_excludes_zero": (
                            lower > 0 or upper < 0
                        ),
                        "primary_analysis": (
                            block_length == PRIMARY_BLOCK_LENGTH
                        ),
                    })

                # Overall macro bootstrap:
                # independently resample days within each client,
                # then average the six client-level differences.
                bootstrap_macro = np.empty(N_BOOTSTRAP)

                for i in range(N_BOOTSTRAP):
                    client_means = []

                    for client in CLIENTS:
                        sample = moving_block_bootstrap(
                            client_differences[client],
                            block_length,
                            rng,
                        )

                        client_means.append(np.mean(sample))

                    bootstrap_macro[i] = np.mean(client_means)

                observed_macro = np.mean([
                    np.mean(client_differences[client])
                    for client in CLIENTS
                ])

                lower = np.percentile(bootstrap_macro, 2.5)
                upper = np.percentile(bootstrap_macro, 97.5)

                overall_results.append({
                    "metric": metric.upper(),
                    "comparison": f"Chronos-2 vs {model}",
                    "block_length_days": block_length,
                    "macro_mean_difference": observed_macro,
                    "ci_95_lower": lower,
                    "ci_95_upper": upper,
                    "ci_excludes_zero": (
                        lower > 0 or upper < 0
                    ),
                    "primary_analysis": (
                        block_length == PRIMARY_BLOCK_LENGTH
                    ),
                })

                print(
                    f"{metric.upper()} | {model} | "
                    f"block={block_length} days | "
                    f"macro difference={observed_macro:.4f} | "
                    f"95% CI [{lower:.4f}, {upper:.4f}]"
                )

    # Save results
    client_df = pd.DataFrame(client_results)
    overall_df = pd.DataFrame(overall_results)

    client_df.to_csv(OUTPUT_CLIENT, index=False)
    overall_df.to_csv(OUTPUT_OVERALL, index=False)

    print("\n==========================================")
    print("PAIRED BLOCK BOOTSTRAP COMPLETE")
    print("==========================================")

    print(f"\nClient results:\n{OUTPUT_CLIENT}")
    print(f"\nOverall results:\n{OUTPUT_OVERALL}")

    print("\nPrimary overall results (3-day blocks):")

    print(
        overall_df[
            overall_df["primary_analysis"]
        ][
            [
                "metric",
                "comparison",
                "macro_mean_difference",
                "ci_95_lower",
                "ci_95_upper",
                "ci_excludes_zero",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
