
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

print("=" * 65)
print("SEARCHING FOR CHRONOS DEVELOPMENT PREDICTION FILES")
print("=" * 65)

for path in (ROOT / "results").rglob("*.csv"):

    if "chronos" not in path.name.lower():
        continue

    try:
        df = pd.read_csv(path)

        if "client" not in df.columns:
            continue

        clients = sorted(df["client"].astype(str).unique())

        print(f"\nFile: {path.relative_to(ROOT)}")
        print("Rows:", len(df))
        print("Clients:", clients)

    except Exception as error:
        print(f"\nCould not inspect {path.name}: {error}")
