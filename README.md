# Electricity Load Forecasting Experiments

This repository studies short-term hourly electricity-load forecasting for six clients from the UCI Electricity Load Diagrams 2011-2014 dataset. The research question is whether lightweight adaptation can improve short-term forecasts from the pretrained Amazon Chronos-2 foundation model when only limited completed history is available.

The project compares:

1. Seasonal Naive
2. Gradient Boosting
3. Frozen Chronos-2
4. Chronos-2 with Ridge residual adaptation
5. Chronos-2 with Horizon Bias adaptation

The existing final evidence indicates that frozen Chronos-2 outperformed the two lightweight adapters in the six-client final experiment. This repository preserves that result and should not be used to relabel or overwrite the existing final predictions or metrics.

## Experimental protocol

- Dataset: UCI Electricity Load Diagrams 2011-2014
- Selected clients: `MT_329`, `MT_283`, `MT_171`, `MT_263`, `MT_312`, `MT_158`
- Frequency: hourly
- Forecast horizon: 24 hours
- Chronological training split: 80%
- Development windows: 30
- Final-test windows: 30
- Chronos context: 672 hours
- Outlier removal: disabled
- Adapter residual history: 672 completed observations

The chronological split, horizon, window structure, context length, and adapter update rule are research invariants. Adapter corrections must be trained or calculated only from completed residual history. Current-window actual values must not influence that window's forecast. Historical and final-test observations must not be used to train baselines or tune final-test models.

## Repository layout

- `config/selected_clients.json`: central experiment configuration
- `data/raw/`: source UCI file (normally supplied separately and ignored by Git)
- `data/processed/`: prepared six-client hourly CSVs
- `notebooks/`: original exploratory and experiment scripts
- `scripts/`: canonical and audit runners
- `src/forecasting/`: shared configuration, data, metrics, validation, baseline, Chronos, adapter, and statistics utilities
- `tests/`: focused shared-utility tests
- `results/tables/`: research tables and prediction outputs
- `results/figures/`: research figures
- `PROJECT_AUDIT.md`: repository audit and methodology findings

The scripts under `notebooks/` are ordinary Python scripts rather than Jupyter notebooks. The exploratory scripts are retained for provenance and should not be assumed to be the canonical pipeline.

## Windows 11 / PowerShell setup

Run commands from the repository root.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

`requirements.txt` provides an alternative direct dependency list. It is not a lock file. `pyproject.toml` is the editable-project definition.

The project expects `data/raw/LD2011_2014.txt`. If prepared CSVs are already present, data preparation can be skipped.

## Data preparation

```powershell
python scripts/prepare_data.py
```

The runner writes hourly CSVs to `data/processed/` and a generated summary to `results/tables/selected_clients_summary.generated.csv` by default. Override locations if needed:

```powershell
python scripts/prepare_data.py --raw "data/raw/LD2011_2014.txt" --processed-dir "data/processed" --summary "results/tables/selected_clients_summary.generated.csv"
```

The preparation runner is intended to reproduce the existing 35,063-row-per-client hourly series.

## Tests

```powershell
python -m unittest discover -s tests -v
```

Tests cover shared configuration/ranges, metrics, aligned actuals, prediction completeness, residual-buffer timing, adapter horizon/reset behavior, Chronos quantile projection, moving-block resampling, bootstrap layouts, and repository-data preparation where raw data is available.

## Canonical baseline runner

```powershell
python scripts/run_baselines.py development
python scripts/run_baselines.py final
```

Default output is `.generated_baselines/`. Use `--output-dir`, `--windows`, or `--max-clients` for isolated/smoke runs:

```powershell
python scripts/run_baselines.py development --windows 3 --max-clients 1 --output-dir .tmp_baselines
```

The baseline runner must not use final-test observations for training or tuning.

## Canonical Chronos runner

```powershell
python scripts/run_chronos.py development --windows 1 --max-clients 1 --output-dir .tmp_chronos
python scripts/run_chronos.py final --output-dir .generated_chronos
```

Default Chronos output is `.generated_chronos/`. `--device-map cpu` is the default; use another device-map value only if supported by the installed Chronos/Transformers environment.

Chronos scripts and adapters depend on the external pretrained model/cache and may require network access or an authenticated/available Hugging Face cache. Do not commit model weights or credentials.

## Adapter audit

The MT_329 adapter audit reproduces the established final Ridge and Horizon Bias calculations from existing residual inputs:

```powershell
python scripts/run_adapters.py --output-dir .tmp_adapters
```

This is MT_329-only. Remaining-client historical residual initialization has not been proven by an isolated six-client regeneration and is not claimed here.

For any adapter run:

- the current forecast window is corrected using completed residual history;
- only after the window is completed are actual residual records appended;
- the buffer is limited to the latest 672 records;
- horizons reset to 1-24 for each 24-hour window.

## Independent final metrics audit

```powershell
python scripts/evaluate_results.py --output-dir .tmp_evaluation
```

Use `--input-dir <path>` to read another prediction directory. The runner writes to an isolated output directory and does not overwrite the established recalculated final metrics.

## Paired moving-block bootstrap

Run against established prediction tables and write separately:

```powershell
$env:FORECAST_INPUT_TABLES = (Resolve-Path "results/tables").Path
$env:FORECAST_OUTPUT_TABLES = (Resolve-Path ".").Path + "\.generated_bootstrap"
python notebooks/39_paired_block_bootstrap.py
Remove-Variable FORECAST_INPUT_TABLES,FORECAST_OUTPUT_TABLES
```

Without output environment variables, Script 39 writes to `.generated_bootstrap/` by default. The analysis uses:

- Chronos-2 versus Seasonal Naive, Gradient Boosting, Ridge Adapter, and Horizon Bias Adapter
- paired 24-hour forecast windows aggregated into daily errors
- circular moving blocks
- 1-day and 7-day sensitivity checks
- 3-day blocks as primary
- 10,000 repetitions
- random seed 42

Confidence intervals should be reported as exploratory unless the formal publication methodology separately defines and supports statistical-significance claims.

## Results

- `results/tables/`: prediction, metrics, audit, comparison, and bootstrap CSV files
- `results/figures/`: dataset and profile figures
- Generated canonical smoke/regeneration outputs should use `.generated_*` or `.tmp_*` directories.

Existing final prediction and metric files are research evidence and should not be overwritten. Regenerated results should be saved separately and compared before replacing anything.

## MT_329 Gradient Boosting discrepancy

The repository has an older MT_329 result family and newer development/fair or 30-window implementations. They differ in features, hyperparameters, and/or evaluation protocol. Preserve and label both families; see `PROJECT_AUDIT.md` rather than silently selecting or overwriting one.

## Preservation and cleanup status

Original scripts and outputs have been retained. Exploratory scripts have not been moved, renamed, merged, or deleted. The audit and consolidation plan is documented in `PROJECT_AUDIT.md`.
