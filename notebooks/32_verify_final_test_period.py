
from pathlib import Path
import pandas as pd
import json

ROOT = Path(__file__).resolve().parent.parent

CLIENTS_FILE = ROOT / "config" / "selected_clients.json"
DATA_DIR = ROOT / "data" / "processed"

with open(CLIENTS_FILE, "r") as file:
    config = json.load(file)

clients = config["clients"]

prediction_length = config["prediction_length"]
development_windows = config["development_windows"]
final_test_windows = config["final_test_windows"]

print("=" * 65)
print("FINAL TEST PERIOD VERIFICATION")
print("=" * 65)

reference_timestamps = None

for client in clients:

    path = DATA_DIR / f"{client}_hourly.csv"

    df = pd.read_csv(path, parse_dates=["timestamp"])

    split_index = int(len(df) * config["training_split"])

    final_start = (
        split_index
        + development_windows * prediction_length
    )

    final_end = (
        final_start
        + final_test_windows * prediction_length
    )

    final_data = df.iloc[final_start:final_end]

    timestamps = final_data["timestamp"].reset_index(drop=True)

    print(f"\nClient: {client}")
    print("Total observations:", len(df))
    print("Training observations:", split_index)
    print("Development observations:",
          development_windows * prediction_length)
    print("Final-test observations:", len(final_data))

    print("Final-test start:", timestamps.iloc[0])
    print("Final-test end:", timestamps.iloc[-1])

    if len(final_data) != 720:
        raise ValueError(
            f"{client}: Expected 720 final observations."
        )

    if reference_timestamps is None:
        reference_timestamps = timestamps
    elif not timestamps.equals(reference_timestamps):
        raise ValueError(
            f"{client}: Final-test timestamps do not match."
        )

print("\n" + "=" * 65)
print("FINAL TEST PERIOD CHECK")
print("=" * 65)
print("PASS: All six clients have 720 observations.")
print("PASS: All six clients share identical timestamps.")
print("\nFinal-test period verified.")
