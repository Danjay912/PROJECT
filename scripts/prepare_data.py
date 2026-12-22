import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.forecasting.config import ExperimentConfig


def prepare_selected_clients(
    raw_path: Path,
    processed_dir: Path,
    summary_path: Path,
    config_path: Path,
) -> pd.DataFrame:
    config = ExperimentConfig.load(config_path)
    if not raw_path.exists():
        raise FileNotFoundError(raw_path)

    raw = pd.read_csv(
        raw_path,
        sep=";",
        decimal=",",
        index_col=0,
        parse_dates=True,
    )
    raw = raw.sort_index()
    processed_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for client in config.clients:
        if client not in raw.columns:
            raise ValueError(f"Client not found: {client}")

        hourly = pd.to_numeric(raw[client], errors="coerce").resample("h").sum()
        hourly = hourly.iloc[1:-1]

        if hourly.isna().any():
            raise ValueError(f"{client} contains missing hourly values")
        if (hourly <= 0).any():
            raise ValueError(f"{client} contains zero or negative hourly values")
        if len(hourly) != 35063:
            raise ValueError(
                f"Unexpected number of observations for {client}: {len(hourly)}"
            )

        pd.DataFrame({
            "timestamp": hourly.index,
            "consumption": hourly.to_numpy(),
        }).to_csv(processed_dir / f"{client}_hourly.csv", index=False)

        summaries.append({
            "client": client,
            "observations": len(hourly),
            "start": hourly.index.min(),
            "end": hourly.index.max(),
            "mean": hourly.mean(),
            "std": hourly.std(),
            "minimum": hourly.min(),
            "maximum": hourly.max(),
            "missing_values": hourly.isna().sum(),
        })

    summary = pd.DataFrame(summaries)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "LD2011_2014.txt",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=PROJECT_ROOT / "results" / "tables" / "selected_clients_summary.generated.csv",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "selected_clients.json",
    )
    args = parser.parse_args()

    summary = prepare_selected_clients(
        args.raw,
        args.processed_dir,
        args.summary,
        args.config,
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
