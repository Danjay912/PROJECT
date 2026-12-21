import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ExperimentConfig:
    clients: tuple[str, ...]
    prediction_length: int
    training_split: float
    development_windows: int
    final_test_windows: int
    chronos_context_hours: int

    @classmethod
    def load(cls, path: Path) -> "ExperimentConfig":
        with path.open("r", encoding="utf-8") as file:
            raw: dict[str, Any] = json.load(file)

        return cls(
            clients=tuple(raw["clients"]),
            prediction_length=int(raw["prediction_length"]),
            training_split=float(raw["training_split"]),
            development_windows=int(raw["development_windows"]),
            final_test_windows=int(raw["final_test_windows"]),
            chronos_context_hours=int(raw["chronos_context_hours"]),
        )

