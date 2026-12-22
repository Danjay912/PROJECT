# Electricity Load Forecasting Experiments

This repository contains scripts for forecasting hourly electricity demand for six clients from the UCI Electricity Load Diagrams 2011–2014 dataset.

The experiments compare frozen Chronos-2 forecasts with seasonal-naive and gradient-boosting baselines, plus residual and horizon-bias adapters.

## Layout

- `config/` - experiment configuration
- `data/processed/` - prepared hourly client series
- `notebooks/` - exploratory and experiment scripts
- `results/` - figures and generated result tables
- `src/forecasting/` - shared configuration, data-loading, metrics, and validation utilities
- `scripts/` - canonical parameterized experiment runners
- `tests/` - focused tests for shared utilities

The scripts in `notebooks/` are ordinary Python scripts rather than Jupyter notebooks. Run them from the repository root.

## Setup

Create an environment and install the project:

```powershell

An alternative dependency list for environments that do not use editable installs is available in `requirements.txt`.powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

The project expects the UCI source data at `data/raw/LD2011_2014.txt` and prepared hourly client CSVs in `data/processed/`.

## Tests

```powershell
python -m unittest discover -s tests -v
```

## Canonical baseline runner

Run the baseline models for all configured clients:

```powershell
python scripts/run_baselines.py development
python scripts/run_baselines.py final
```

The runner writes canonical prediction and metrics CSVs to `results/tables/`. Use `--windows` for a smoke run and `--max-clients` to limit the clients processed.

## Canonical Chronos runner

Run Chronos-2 for development or final-test windows:

```powershell
python scripts/run_chronos.py development --windows 1 --max-clients 1 --output-dir .tmp_chronos
python scripts/run_chronos.py final --output-dir results/generated
```

Use `--device-map cpu` (the default) or another device value supported by the installed Chronos/Transformers environment.

## Independent final metrics audit

Recalculate final-test metrics without overwriting established research outputs:

```powershell
python scripts/evaluate_results.py --output-dir .tmp_evaluation
```

Use `--input-dir <path>` to audit prediction CSVs from another directory. The runner writes an independent recalculation CSV in the selected output directory.

The existing scripts are experimental and have evolved independently. Prefer the shared utilities in `src/forecasting/` for new work, and treat `notebooks/29b_*`, `29c_*`, `29d_*`, `31_*`, `32_*`, `37_*`, and `38_*` as audit/diagnostic tools rather than the canonical model pipeline.
