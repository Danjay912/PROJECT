
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "tables"

files = [
    "chronos_final_test_forecasts.csv",
    "chronos_test_forecast.csv",
    "chronos_independent_prediction_check.csv",
    "final_baseline_comparison.csv",
    "final_adapter_comparison.csv",
]

for filename in files:
    path = RESULTS / filename

    print("\n" + "=" * 70)
    print(filename)

    if not path.exists():
        print("NOT FOUND")
        continue

    df = pd.read_csv(path)

    print("Rows:", len(df))
    print("Columns:", list(df.columns))
    print("\nFirst five rows:")
    print(df.head().to_string(index=False))

    for col in df.columns:
        if "client" in col.lower() or "model" in col.lower():
            print(f"\n{col} values:")
            print(df[col].value_counts().to_string())

    if "timestamp" in df.columns:
        dates = pd.to_datetime(df["timestamp"], errors="coerce")
        print("\nFirst timestamp:", dates.min())
        print("Last timestamp:", dates.max())

print("\nINSPECTION COMPLETE")
