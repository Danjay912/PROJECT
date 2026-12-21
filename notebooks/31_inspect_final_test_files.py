
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

print("=" * 70)
print("FINAL TEST FILE INSPECTION")
print("=" * 70)

for path in sorted(RESULTS.rglob("*.csv")):

    filename = path.name.lower()

    if "final" not in filename:
        continue

    try:
        df = pd.read_csv(path)

        print(f"\nFile: {path.relative_to(ROOT)}")
        print("Rows:", len(df))
        print("Columns:", list(df.columns))

        if "client" in df.columns:
            print(
                "Clients:",
                sorted(df["client"].astype(str).unique())
            )

        if "timestamp" in df.columns:
            timestamps = pd.to_datetime(
                df["timestamp"], errors="coerce"
            )

            print("First timestamp:", timestamps.min())
            print("Last timestamp:", timestamps.max())

    except Exception as error:
        print(f"Could not inspect file: {error}")

print("\nInspection completed.")
