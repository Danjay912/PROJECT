
from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# 1. PATHS AND EXPECTED EXPERIMENT SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "tables"

CLIENTS = [
    "MT_329",
    "MT_283",
    "MT_171",
    "MT_263",
    "MT_312",
    "MT_158"
]

EXPECTED_OBSERVATIONS = 720
EXPECTED_WINDOWS = 30

OUTPUT_CLIENT = RESULTS_DIR / "final_six_client_comparison.csv"
OUTPUT_SUMMARY = RESULTS_DIR / "final_overall_model_summary.csv"
OUTPUT_IMPROVEMENTS = RESULTS_DIR / "final_model_improvements.csv"


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def find_column(df, possible_names, description, file_path):

    lookup = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for name in possible_names:
        if name.lower() in lookup:
            return lookup[name.lower()]

    raise ValueError(
        f"\nCould not find the {description} column in:\n"
        f"{file_path}\n"
        f"Available columns: {list(df.columns)}"
    )


def normalize_model_name(name):

    name = str(name).strip().lower()

    aliases = {
        "seasonal naive": "Seasonal Naive",
        "seasonal_naive": "Seasonal Naive",
        "seasonal naive baseline": "Seasonal Naive",

        "gradient boosting": "Gradient Boosting",
        "gradient_boosting": "Gradient Boosting",
        "gradient boosting baseline": "Gradient Boosting",

        "chronos": "Frozen Chronos-2",
        "chronos-2": "Frozen Chronos-2",
        "frozen chronos": "Frozen Chronos-2",
        "frozen chronos-2": "Frozen Chronos-2",
        "chronos-2 frozen": "Frozen Chronos-2",

        "ridge": "Ridge Adapter",
        "ridge adapter": "Ridge Adapter",
        "chronos-2 + ridge adapter": "Ridge Adapter",

        "horizon bias": "Horizon Bias Adapter",
        "chronos-2 + horizon bias adapter": "Horizon Bias Adapter",
        "horizon_bias": "Horizon Bias Adapter",
        "horizon bias adapter": "Horizon Bias Adapter"
    }

    if name not in aliases:
        raise ValueError(
            f"Unknown model name: '{name}'. "
            "Please check the source metrics file."
        )

    return aliases[name]


def load_metrics_file(path, default_client=None):

    if not path.exists():
        raise FileNotFoundError(
            f"\nRequired results file not found:\n{path}"
        )

    df = pd.read_csv(path)

    client_col = find_column(
        df,
        ["client"],
        "client",
        path
    ) if "client" in [str(c).lower() for c in df.columns] else None

    model_col = find_column(
        df,
        ["model", "method"],
        "model",
        path
    )

    mae_col = find_column(
        df,
        ["mae"],
        "MAE",
        path
    )

    rmse_col = find_column(
        df,
        ["rmse"],
        "RMSE",
        path
    )

    if client_col is None:
        if default_client is None:
            raise ValueError(
                f"No client column in {path}"
            )

        df["client"] = default_client
        client_col = "client"

    result = pd.DataFrame({
        "client": df[client_col].astype(str),
        "model": df[model_col].apply(normalize_model_name),
        "MAE": pd.to_numeric(df[mae_col], errors="raise"),
        "RMSE": pd.to_numeric(df[rmse_col], errors="raise")
    })

    result["source_file"] = path.name

    return result


# ============================================================
# 3. LOAD MT_329 RESULTS
# ============================================================

print("=" * 70)
print("CONSOLIDATING FINAL SIX-CLIENT RESULTS")
print("=" * 70)

print("\nLoading MT_329 results...")

mt329_baselines = load_metrics_file(
    RESULTS_DIR / "final_baseline_comparison.csv",
    default_client="MT_329"
)

mt329_adapters = load_metrics_file(
    RESULTS_DIR / "final_adapter_comparison.csv",
    default_client="MT_329"
)

mt329 = pd.concat(
    [mt329_baselines, mt329_adapters],
    ignore_index=True
)

# The adapter comparison also contains Frozen Chronos.
# Remove the duplicate, keeping the baseline comparison version.
mt329 = mt329.drop_duplicates(
    subset=["client", "model"],
    keep="first"
)

print("MT_329 results loaded.")


# ============================================================
# 4. LOAD THE REMAINING FIVE CLIENTS
# ============================================================

print("\nLoading results for the remaining five clients...")

chronos_other = load_metrics_file(
    RESULTS_DIR / "chronos_remaining_clients_final_metrics.csv"
)

baselines_other = load_metrics_file(
    RESULTS_DIR / "baselines_remaining_clients_final_metrics.csv"
)

adapters_other = load_metrics_file(
    RESULTS_DIR / "adapters_remaining_clients_final_metrics.csv"
)

other_clients = pd.concat(
    [chronos_other, baselines_other, adapters_other],
    ignore_index=True
)

# The baseline and adapter files may also contain Chronos.
# Remove duplicate client/model combinations.
other_clients = other_clients.drop_duplicates(
    subset=["client", "model"],
    keep="first"
)

print("Remaining client results loaded.")


# ============================================================
# 5. COMBINE ALL SIX CLIENTS
# ============================================================

all_results = pd.concat(
    [mt329, other_clients],
    ignore_index=True
)

# Retain only the six selected clients.
all_results = all_results[
    all_results["client"].isin(CLIENTS)
].copy()

# Required five forecasting methods.
MODELS = [
    "Seasonal Naive",
    "Gradient Boosting",
    "Frozen Chronos-2",
    "Ridge Adapter",
    "Horizon Bias Adapter"
]

# Sort into a consistent order.
all_results["client"] = pd.Categorical(
    all_results["client"],
    categories=CLIENTS,
    ordered=True
)

all_results["model"] = pd.Categorical(
    all_results["model"],
    categories=MODELS,
    ordered=True
)

all_results = all_results.sort_values(
    ["client", "model"]
).reset_index(drop=True)


# ============================================================
# 6. VALIDATE COMPLETENESS
# ============================================================

print("\nValidating the consolidated results...")

expected_rows = len(CLIENTS) * len(MODELS)

if len(all_results) != expected_rows:
    print("\nActual rows:", len(all_results))
    print("Expected rows:", expected_rows)

    print("\nMissing client/model combinations:")

    for client in CLIENTS:
        present = set(
            all_results[
                all_results["client"] == client
            ]["model"].astype(str)
        )

        missing = set(MODELS) - present

        if missing:
            print(client, ":", sorted(missing))

    raise ValueError(
        "The consolidated results do not contain "
        "all six clients and five models."
    )

if all_results.duplicated(
    subset=["client", "model"]
).any():
    raise ValueError(
        "Duplicate client/model combinations found."
    )

if not np.isfinite(
    all_results[["MAE", "RMSE"]].to_numpy()
).all():
    raise ValueError(
        "Non-finite MAE or RMSE values found."
    )

if (all_results[["MAE", "RMSE"]] < 0).any().any():
    raise ValueError("Negative error values found.")

print("PASS: 30 client/model combinations.")
print("PASS: No duplicate combinations.")
print("PASS: All MAE and RMSE values are valid.")


# ============================================================
# 7. CREATE CLIENT-LEVEL COMPARISON
# ============================================================

client_comparison = all_results[
    ["client", "model", "MAE", "RMSE"]
].copy()

client_comparison.to_csv(
    OUTPUT_CLIENT,
    index=False
)


# ============================================================
# 8. CREATE OVERALL MODEL SUMMARY
# ============================================================

summary_rows = []

for model in MODELS:

    subset = all_results[
        all_results["model"] == model
    ]

    summary_rows.append({
        "model": model,
        "clients": subset["client"].nunique(),
        "observations_per_client": EXPECTED_OBSERVATIONS,
        "total_observations": (
            EXPECTED_OBSERVATIONS * len(CLIENTS)
        ),
        "macro_MAE": subset["MAE"].mean(),
        "macro_RMSE": subset["RMSE"].mean()
    })

summary = pd.DataFrame(summary_rows)

summary.to_csv(
    OUTPUT_SUMMARY,
    index=False
)


# ============================================================
# 9. CALCULATE IMPROVEMENT OVER BASELINES
# ============================================================

improvement_rows = []

for client in CLIENTS:

    subset = all_results[
        all_results["client"] == client
    ].set_index("model")

    seasonal_mae = subset.loc[
        "Seasonal Naive", "MAE"
    ]

    seasonal_rmse = subset.loc[
        "Seasonal Naive", "RMSE"
    ]

    gb_mae = subset.loc[
        "Gradient Boosting", "MAE"
    ]

    gb_rmse = subset.loc[
        "Gradient Boosting", "RMSE"
    ]

    for model in MODELS:

        mae = subset.loc[model, "MAE"]
        rmse = subset.loc[model, "RMSE"]

        improvement_rows.append({
            "client": client,
            "model": model,
            "MAE_improvement_vs_seasonal_naive_pct": (
                (seasonal_mae - mae) / seasonal_mae
            ) * 100,
            "RMSE_improvement_vs_seasonal_naive_pct": (
                (seasonal_rmse - rmse) / seasonal_rmse
            ) * 100,
            "MAE_improvement_vs_gradient_boosting_pct": (
                (gb_mae - mae) / gb_mae
            ) * 100,
            "RMSE_improvement_vs_gradient_boosting_pct": (
                (gb_rmse - rmse) / gb_rmse
            ) * 100
        })

improvements = pd.DataFrame(improvement_rows)

improvements.to_csv(
    OUTPUT_IMPROVEMENTS,
    index=False
)


# ============================================================
# 10. PRINT FINAL RESULTS
# ============================================================

print("\n" + "=" * 70)
print("FINAL SIX-CLIENT COMPARISON")
print("=" * 70)

print(
    client_comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n" + "=" * 70)
print("OVERALL MODEL SUMMARY")
print("=" * 70)

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n" + "=" * 70)
print("AVERAGE IMPROVEMENT OVER BASELINES")
print("=" * 70)

average_improvements = improvements.groupby(
    "model"
)[[
    "MAE_improvement_vs_seasonal_naive_pct",
    "RMSE_improvement_vs_seasonal_naive_pct",
    "MAE_improvement_vs_gradient_boosting_pct",
    "RMSE_improvement_vs_gradient_boosting_pct"
]].mean()

print(
    average_improvements.to_string(
        float_format=lambda x: f"{x:.2f}%"
    )
)


# ============================================================
# 11. CHRONOS WIN COUNTS
# ============================================================

print("\n" + "=" * 70)
print("MODEL WIN COUNTS")
print("=" * 70)

mae_wins = (
    all_results.loc[
        all_results.groupby("client")["MAE"].idxmin()
    ]["model"]
    .astype(str)
    .value_counts()
)

rmse_wins = (
    all_results.loc[
        all_results.groupby("client")["RMSE"].idxmin()
    ]["model"]
    .astype(str)
    .value_counts()
)

print("\nLowest MAE by client:")
print(mae_wins.to_string())

print("\nLowest RMSE by client:")
print(rmse_wins.to_string())


# ============================================================
# 12. SAVE AND FINISH
# ============================================================

print("\nSaved files:")
print(OUTPUT_CLIENT)
print(OUTPUT_SUMMARY)
print(OUTPUT_IMPROVEMENTS)

print("\nPASS: Final comparison contains six clients and five models.")
print("Final consolidation completed.")
