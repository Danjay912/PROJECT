
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

missing_clients = ["MT_329", "MT_283"]

print("=" * 65)
print("SEARCHING FOR MISSING DEVELOPMENT PREDICTIONS")
print("=" * 65)

for path in RESULTS.rglob("*.csv"):

    try:
        df = pd.read_csv(path)

        if "client" not in df.columns:
            continue

        if "timestamp" not in df.columns:
            continue

        if "actual" not in df.columns:
            continue

        clients = set(df["client"].astype(str).unique())
        matching = clients.intersection(missing_clients)

        if not matching:
            continue

        prediction_columns = [
            column for column in df.columns
            if "prediction" in column.lower()
        ]

        if not prediction_columns:
            continue

        print(f"\nFile: {path.relative_to(ROOT)}")
        print("Rows:", len(df))
        print("Clients:", sorted(matching))
        print("Prediction columns:", prediction_columns)

        for client in sorted(matching):
            count = (df["client"].astype(str) == client).sum()
            print(f"  {client}: {count} records")

    except Exception:
        continue

print("\nSearch completed.")
