# Project Audit

Audit date: 2026-12-22

This is Stage 1 of the requested repository audit. It documents the current project without moving, deleting, or modifying research scripts or results. Existing uncommitted work was not discarded.

## Executive summary

The repository is an extensive Python research project, rather than a small application. It contains:

- 42 scripts under `notebooks/`
- 1 canonical baseline runner under `scripts/`
- 5 shared modules under `src/forecasting/`
- 5 unit tests under `tests/`
- 6 prepared hourly client CSVs under `data/processed/`
- 108 CSV files under `results/tables/`
- 3 PNG figures under `results/figures/`

The project has strong evidence of a substantial experimental workflow: dataset preparation, client selection, baseline and Chronos experiments, residual/horizon-bias adapters, final-test evaluation, audits, comparison tables, and paired block bootstrap. The main maintainability problem is that much of the work is duplicated across sequential and phase-specific scripts. The canonical baseline runner and shared modules are useful foundations, but the repository is not yet a single reproducible pipeline.

At audit time, Git was clean except for an untracked `project_python_files.txt`. This file is a large (approximately 1.8 MB) repository/Python inventory artifact and should not be assumed to be source data or documentation. It was not inspected as a source of secrets or opened in the terminal. No credential/API-key-like strings were found by an editor text search over project sources excluding `.venv/`, `.git/`, and this inventory file.

## Repository structure

```text
PROJECT/
|-- config/
|   `-- selected_clients.json
|-- data/
|   |-- processed/              6 hourly client CSVs
|   `-- raw/                    source dataset is ignored and not tracked
|-- notebooks/                  42 Python experiment scripts
|-- scripts/
|   `-- run_baselines.py        canonical baseline runner added previously
|-- src/forecasting/
|   |-- config.py
|   |-- data.py
|   |-- metrics.py
|   |-- validation.py
|   `-- __init__.py
|-- tests/
|   `-- test_shared_utilities.py
|-- results/
|   |-- figures/
|   `-- tables/
|-- README.md
|-- pyproject.toml
|-- .gitignore
|-- project_python_files.txt    untracked inventory artifact
`-- .venv/                      ignored local environment
```

Raw and processed data are excluded by `.gitignore`. The repository therefore depends on local or separately supplied data for exact reproduction. `requirements.txt` is absent. The `pyproject.toml` is the only dependency metadata.

## Configuration

[config/selected_clients.json](C:/Users/ayman/Desktop/School%20Stuff/MASTERS/ADVANCED%20AI/PROJECT/config/selected_clients.json) defines:

- dataset name
- six clients
- hourly/sum preparation
- 24-hour horizon
- 80/20 training split
- 30 development windows
- 30 final-test windows
- 672-hour Chronos context
- no outlier removal

This is the clearest central configuration, although several scripts still duplicate or hard-code settings and client lists.

## Script inventory and purpose

### Data preparation and initial analysis

| Script | Purpose |
|---|---|
| `01_inspect_dataset.py` | Loads raw data and prints basic shape/date/missing-value checks |
| `02_explore_electricity.py` | Dataset exploration and aggregate plots/statistics |
| `03_select_client.py` | Initial client prioritization/selection analysis |
| `04_analyze_selected_client.py` | Initial selected-series analysis |
| `05_prepare_forecasting_data.py` | One-client hourly resampling/preparation example |
| `21_analyse_client_selection.py` | Expanded client-selection analysis |
| `22_inspect_selected_clients.py` | Profiles selected-client series |
| `23_check_selected_client_quality.py` | Checks quality of selected clients |
| `24_prepare_selected_clients.py` | Prepares configured clients and writes the canonical processed hourly CSVs |

Scripts 01-05 and 21-24 overlap at dataset loading, client selection, hourly resampling, and quality checks. This overlap is partly chronological: later scripts appear to supersede earlier experiments. The chronology should be preserved until verified.

### Baselines

| Script | Purpose |
|---|---|
| `06_seasonal_naive_baseline.py` | Initial seasonal-naive development baseline |
| `07_gradient_boosting_baseline.py` | Initial horizon-specific gradient-boosting baseline |
| `12_fair_baseline_comparison.py` | Fairer initial baseline comparison |
| `13_gradient_boosting_fair_evaluation.py` | Fair/tuned gradient-boosting evaluation |
| `27_evaluate_baselines_all_clients.py` | All-client development baselines |
| `20_evaluate_baselines_final_test.py` | Early/focused final-test baseline evaluation |
| `34_evaluate_baselines_final_all_clients.py` | All-client final-test baselines |
| `scripts/run_baselines.py` | Parameterized canonical baseline runner using shared modules |

The canonical runner uses only observations before each forecast origin and trains gradient-boosting models only on the original 80% training period. It should be compared with 27/34/20 rather than assumed equivalent until full reproduction matches are demonstrated.

The task's stated MT_329 development discrepancy is present in the repository's historical outputs and deserves explicit provenance: an older result and a newer reproducible implementation differ. The audit should not select a winner or overwrite either.

### Chronos-2

| Script | Purpose |
|---|---|
| `08_test_chronos2.py` | Small Chronos-2 smoke test |
| `09_evaluate_chronos2.py` | Initial Chronos-2 evaluation |
| `10_evaluate_chronos2_expanded.py` | Expanded Chronos-2 evaluation |
| `11_evaluate_chronos2_history_budgets.py` | Context/history-budget experiment |
| `25_evaluate_chronos2_MT283.py` | MT_283-focused Chronos-2 experiment |
| `26_evaluate_chronos2_all_clients.py` | All-client development Chronos-2 |
| `18_generate_final_test_forecasts.py` | Focused/final-test Chronos forecast generation |
| `33_generate_chronos_final_all_clients.py` | All-client final-test Chronos-2 forecast generation |

Chronos scripts overlap heavily in model loading, context construction, rolling windows, quantiles/predictions, and metrics. 11 is methodologically distinct for history-budget experiments and should be retained as an experiment, not blindly merged into canonical 26/33. 25 is client-focused and may be superseded but should not be removed until 26 coverage is proven.

### Adapters and residual experiments

| Script | Purpose |
|---|---|
| `14_generate_chronos_residual_training_data.py` | Builds residual training data |
| `15_train_residual_adapter.py` | Initial rolling Ridge residual adapter |
| `16_diagnose_residual_adapter.py` | Adapter diagnostics |
| `17_horizon_bias_adapter.py` | Horizon-bias correction experiment |
| `19_evaluate_adapters_final_test.py` | Focused/final-test adapter evaluation |
| `28_evaluate_adapters_all_clients.py` | All-client development adapters |
| `35_evaluate_adapters_final_all_clients.py` | All-client final-test adapter evaluation |

`35` creates a rolling residual buffer, fits Ridge/horizon-bias models only after loading completed history, and appends each completed window after producing that window's correction. Current-window actuals are used to create records after forecast generation, not to train or correct the same window. This should be preserved and tested.

### Validation/comparison/audit

| Script | Purpose |
|---|---|
| `29_validate_development_results.py` | Development result standardization/validation |
| `29b_find_chronos_files.py` | Locates Chronos result variants |
| `29c_find_missing_predictions.py` | Reports missing prediction files |
| `29d_validate_complete_development_results.py` | Complete development-result validation |
| `30_create_development_comparison.py` | Development comparison tables |
| `31_inspect_final_test_files.py` | Inspects final-test file inventory |
| `32_verify_final_test_period.py` | Verifies final-test period |
| `37_audit_final_predictions.py` | Small final-prediction audit |
| `38_recalculate_final_metrics.py` | Independent metric recalculation |
| `36_create_final_results_comparison.py` | Final six-client model comparison |
| `39_paired_block_bootstrap.py` | Paired moving-block bootstrap |

These scripts are strongly overlapping audit/comparison tools. They should be consolidated only after their schemas and historical artifacts are fully mapped. 29b/29c/31/37 are likely diagnostic helpers, while 29/29d/32/38 contain reusable checks.

### Shared code and tests

| File | Purpose |
|---|---|
| `src/forecasting/config.py` | Dataclass-based central config loader |
| `src/forecasting/data.py` | Hourly client loading and experiment-range calculation |
| `src/forecasting/metrics.py` | Shared MAE/RMSE calculation |
| `src/forecasting/validation.py` | Cross-model actual alignment checks |
| `scripts/run_baselines.py` | Canonical parameterized baseline runner |
| `tests/test_shared_utilities.py` | Shared config/range/metric/alignment tests |

The existing test suite was executed during audit: 5 tests passed. The test suite currently covers shared utilities only; it does not cover all requested research invariants.

## Duplicate and overlapping functionality

1. **Repeated project-root/config/result path setup** appears in many scripts.
2. **Repeated raw/processed hourly loading and timestamp/duplicate/missing-value checks** appear in nearly every model runner.
3. **Repeated chronological split/window calculation** appears in baseline, Chronos, adapter, and audit scripts.
4. **Repeated MAE/RMSE and RMSE construction** appear throughout the notebooks.
5. **Repeated Chronos model loading and forecast generation** appear in 08-11, 14, 18, 25-26, 28, 33, and 35.
6. **Repeated baseline feature construction and horizon-specific training** appear in 07, 13, 27, 34, and 20.
7. **Repeated final-file discovery/normalization/comparison** appear in 29-38.
8. **Repeated residual-feature construction** appear in 15/17/19/28/35.
9. **Numerous per-client and combined result files** in `results/tables/` represent intermediate, development, final, audit, and recalculation variants.

Some duplicate scripts represent actual experiments (MT_283-focused work, fair baselines, history budgets, diagnostic work). Duplication should be treated as provenance, not automatically removed.

## Notable current risks and inconsistencies

### Data and reproducibility

- Raw data and processed data are ignored and therefore may not be available in a fresh clone.
- No `requirements.txt` or lock file is present. `pyproject.toml` has four direct dependencies but lacks an explicit Chronos extras/version pin.
- Local `.venv/` is ignored and should not be committed.
- The README does not yet document the complete research objective, protocol, or all canonical reproduction commands.
- `project_python_files.txt` is untracked and should be identified as accidental/generated inventory rather than source or documentation.

### Methodology

- Final-test observations must not train baselines or tune models. Baseline canonical code correctly appears to use only original training-period origins, but this should be tested and matched against 34.
- Adapter scripts need explicit regression tests for residual-buffer timing. The observed 35 pattern appears to add current-window actual residuals only after correction for that window, but this is not yet protected by tests.
- Final Chronos/adapters may depend on existing prediction files rather than recomputing Chronos in one canonical flow.
- Chronos scripts may have differing floating point types, API calls, quantile handling, or context construction. These need schema/result comparisons before consolidation.
- The historical MT_329 Gradient Boosting discrepancy must be preserved in documentation and not silently reconciled.

### Results and schemas

- Existing prediction files use multiple schemas: older MT_329 baselines use `seasonal_naive` and `gradient_boosting`; final combined baselines use suffixed `_prediction` columns; Chronos/adapters use `prediction`, `residual`, quantile, and corrected-prediction fields.
- Bootstrap `39` now supports MT_329 by adding a client column in memory and supports combined remaining-client files. It should be retained, but it remains hard-coded to filenames/clients and needs tests for all requested alternatives and schemas.
- Bootstrap's actual alignment tolerance in shared validation is currently 0.001 absolute plus 1e-7 relative, because CSV exports differ at rounding precision. This is a documented precision tolerance, not evidence of exact identity.
- The bootstrap script reports CIs and `ci_excludes_zero`, but the repository should clearly distinguish exploratory CIs from formal significance; test/research protocol should not imply formal significance from CIs alone.
- The bootstrap's primary 3-day circular-block analysis and 1/7-day sensitivity are present in the script. 10,000 repetitions and seed 42 are configured.

### Syntax/code observations

- All 42 scripts plus the canonical runner/shared modules compile in the environment used previously for project work, but a repository-wide compile audit was not required to create this report and should be repeated during refactor.
- `project_python_files.txt` and `notebooks/39_paired_block_bootstrap.py` are untracked/tracked status distinctions should be rechecked before staging.
- The canonical baseline runner has smoke-only/full-run distinction and should validate requested window counts against configured/available ranges.

## Recommended retention

Retain:

- `config/selected_clients.json`
- `24_prepare_selected_clients.py` or a shared replacement
- Canonical baseline, Chronos, adapter, and evaluate runners eventually
- `29`, `29d`, `32`, `38`, and reusable portions of `36`
- `39_paired_block_bootstrap.py`
- `src/forecasting/*`
- `tests/*`
- All original prediction, metrics, and figure outputs
- Experiment scripts whose purpose is distinct (history budgets, fair baselines, diagnostics)

Do not remove or overwrite the MT_329 historical discrepancy or existing final output artifacts.

## Merge candidates

### Baselines

Merge canonical behavior from 27/34 and, where confirmed, 20/MT_329-specific flows into a phase/config-driven baseline runner. Keep 06/07/12/13 as experiment history or archive them after canonical equivalence is established.

### Chronos

Merge 26/33 into a canonical Chronos runner parameterized by phase/client/context. Retain 11 separately for history-budget experiments. 25 should remain until all-client 26 coverage is proven for MT_283. 18/09/10 are likely early versions.

### Adapters

Merge 28/35 into a canonical adapter runner with strict residual-buffer functions. Keep 14-17/19 as source experiments and diagnostics until behavior is mapped. 35 is likely the strongest source for final rolling behavior.

### Audit/comparison

Merge reusable checks from 29/29d/32/37/38 and 36 into validation/evaluation modules. 29b/29c/31 should become diagnostic utilities or remain archived rather than top-level pipeline stages.

## Archive candidates

The following are reasonable archive candidates only after their functionality has been preserved and verified:

- `08_test_chronos2.py` if canonical smoke coverage is added
- `29b_find_chronos_files.py`
- `29c_find_missing_predictions.py`
- `31_inspect_final_test_files.py`
- Possibly 37 if 38/validation subsumes it

Most 01-24 and early 06-20 scripts may be better archived as exploratory history rather than silently merged, because the repository appears to preserve successive experiments and methodology decisions.

## Safe-to-remove candidates

No existing tracked research script or result is classified as safe for deletion at this stage. Safe removal requires proof that:

1. all unique observations/results are preserved;
2. unique functions/experiments are represented elsewhere or in archive;
3. downstream file dependencies are known;
4. final predictions and metrics are unchanged;
5. tests or an audit manifest verify equivalence.

The untracked `project_python_files.txt` is likely cleanup/diagnostic inventory rather than research output, but because it is untracked and may contain generated/local data, it should be confirmed with the project owner before moving or deleting.

## Proposed final structure

```text
PROJECT/
|-- config/
|-- data/
|   |-- raw/
|   `-- processed/
|-- src/forecasting/
|   |-- config.py
|   |-- data.py
|   |-- baselines.py
|   |-- chronos.py
|   |-- adapters.py
|   |-- metrics.py
|   |-- validation.py
|   `-- statistics.py
|-- scripts/
|   |-- prepare_data.py
|   |-- run_baselines.py
|   |-- run_chronos.py
|   |-- run_adapters.py
|   |-- evaluate_results.py
|   `-- run_bootstrap.py
|-- tests/
|-- archive/
|   `-- exploratory_scripts/
|-- results/
|   |-- predictions/
|   |-- tables/
|   `-- figures/
|-- README.md
|-- PROJECT_AUDIT.md
|-- pyproject.toml
`-- requirements.txt
```

This is a proposed target, not an instruction to move files in Stage 1.

## Consolidation principles

- Shared loading, ranges, schemas, metrics, validation, and residual timing should live in `src/forecasting`.
- Keep the five model families separate and identifiable.
- Keep data preparation separate from model execution.
- Keep statistical/bootstrap analysis separate from training.
- Keep original scripts and outputs until canonical replacements are verified.
- Archive rather than delete exploratory scripts.
- Preserve 24-hour forecasts, 30/30 windows, 672-hour context, 80/20 chronological split, and adapter update behavior.
- Preserve existing final predictions and metrics unless an independently demonstrated bug requires an explicit, documented correction.

## Reproducibility risks to address before refactor

1. Data availability: raw/processed data are ignored and may not be recoverable from a fresh clone.
2. Dependency reproducibility: no requirements/lock file or pinned Chronos version.
3. Environment drift: `.venv/` is local and ignored.
4. Output provenance: 108+ tables make canonical versus intermediate outputs difficult to identify.
5. Schema drift: multiple prediction column names across old and combined files.
6. MT_329 baseline discrepancy: needs documented side-by-side provenance.
7. Adapter timing: requires dedicated no-leakage tests.
8. Bootstrap schema/file loading: needs tests and canonical input mapping.
9. Statistical interpretation: CIs should be labeled exploratory unless formal study procedures support stronger conclusions.
10. Canonical runner coverage: canonical baseline runner should be compared against existing 27/34/20 outputs before replacing anything.

## Git/secrets audit

- Git status at audit time contained only untracked `project_python_files.txt`.
- Recent commits visible in the local history include README/streamlining and Chronos adaptation work.
- No credential/API-key-like text matches were found in project source/config text searched (excluding `.venv`, `.git`, and the inventory artifact).
- This is not a guarantee that secrets could not exist in binary/local ignored files or Git history. A full secret-pattern and history scan should be performed separately before publication if required.

## Stage 1 conclusion

The repository should be streamlined, but not aggressively. The correct next step is Stage 2: present a cleanup plan for approval, with canonical baseline first, Chronos and adapter runners second, and audit/statistical consolidation third. No existing source or result file should be moved or removed until canonical replacements are validated.

## Revised Stage 1 findings requested before Stage 3

The following additions address the owner's additional Stage 1 requirements. They are investigations and documentation only; no refactor or file move has been performed.

### Residual-adapter leakage trace

#### Ridge residual adapter: `15_train_residual_adapter.py`

For each test window:

1. `current_test` is selected.
2. `previous_test = test[test["window"] < window]` is selected.
3. Historical residuals are concatenated with those earlier completed windows.
4. Only the latest 672 observations are retained.
5. The Ridge model is fit and used for the current window.

The current window's actual values are present in `test`, but `create_features()` is based on `timestamp`, `prediction`, quantiles, and horizon. Residual targets for training come from `historical` plus `previous_test`, not the current window. This is consistent with no same-window residual/actual leakage.

#### Horizon-bias adapter: `17_horizon_bias_adapter.py`

The script follows the same `window < current` history rule, calculates horizon residual means from historical plus previous completed windows, and maps those biases to the current Chronos predictions. It does not use current-window actuals to calculate the bias applied to the current window.

#### All-client final adapter: `35_evaluate_adapters_final_all_clients.py`

The final all-client script:

1. Builds an initial 672-hour residual buffer from historical Chronos forecasts.
2. Adds completed development residuals.
3. Trims the buffer to the latest 672 observations.
4. Fits Ridge and horizon-bias calculations from `residual_buffer`.
5. Generates Ridge/horizon-bias corrections for the current final window.
6. Only afterward adds that current window's actual residual records to the buffer for later windows.

This is the desired chronological update timing for the final adapter experiment. The code should nevertheless receive explicit tests around the boundary between forecast generation and residual-buffer append.

#### All-client development adapter: `28_evaluate_adapters_all_clients.py`

This script has analogous residual-buffer logic and should be traced in the same adapter-specific test pass. The audit does not claim equivalence until 28 and 35 are compared functionally.

### Paired-bootstrap file-loading trace

`39_paired_block_bootstrap.py` has two separate input layouts:

- MT_329 Chronos, baselines, Ridge, and horizon-bias inputs are separate CSV files and do not contain a `client` column.
- The remaining-client combined Chronos/baseline/Ridge/horizon-bias files contain `client` and require filtering.

The current script handles this by adding `chronos_raw["client"] = "MT_329"` only to the MT_329 Chronos in-memory frame. MT_329 baseline and adapter branches load separate files; remaining clients are read and filtered. This is an explicit format adapter, not a speculative fix.

The bootstrap's exact candidate files include:

| Model/layout | MT_329 | Remaining clients |
|---|---|---|
| Chronos | `chronos_final_test_forecasts.csv` | `chronos_remaining_clients_final_predictions.csv` |
| Baselines | `seasonal_naive_final_predictions.csv`, `gradient_boosting_final_predictions.csv` | `baselines_remaining_clients_final_predictions.csv` |
| Ridge adapter | `ridge_adapter_final_predictions.csv` | `ridge_adapter_remaining_clients_final_predictions.csv` |
| Horizon-bias adapter | `horizon_bias_final_predictions.csv` | `horizon_bias_remaining_clients_final_predictions.csv` |

All normalized frames require a timestamp, window, actual, and model prediction. Adapter inputs are normalized on `corrected_prediction`.

The script merges by timestamp and validates 720 observations and 30 24-hour windows. It also now validates every non-Chronos actual column, rather than leaving only the final loop value to be checked. Shared alignment validation uses a 0.001 absolute/1e-7 relative tolerance because MT_329 exports differ only at CSV rounding precision. Larger mismatches remain failures.

Before Stage 3, `39` should receive tests for:

- MT_329/combined layout normalization;
- missing/alternate horizon-bias filenames;
- duplicate timestamps;
- mismatched windows;
- mismatched actual values;
- 720-row/30-window completeness;
- 1/3/7-day resampling;
- reproducibility with seed 42;
- fixed 10,000-repetition output shape.

The script's 3-day circular moving-block analysis, 1/7-day sensitivity checks, 10,000 repetitions, and seed 42 should be retained. CI output should be described as exploratory unless the project's formal methodology/statistical claims justify stronger language.

### MT_329 Gradient Boosting development discrepancy

The repository contains at least two different MT_329 development/older implementations:

- `07_gradient_boosting_baseline.py` is an earlier rolling implementation using MT_329 and the full test range after an 80/20 split.
- `27_evaluate_baselines_all_clients.py` is the newer all-client development implementation using 30 24-hour windows.
- `34_evaluate_baselines_final_all_clients.py` and canonical `scripts/run_baselines.py` use the same broadly defined 24-hour feature set and 24 horizon-specific `HistGradientBoostingRegressor` models for the established final workflow.

Evidence of the discrepancy:

- `07` has 100 boosting iterations, learning rate 0.1, and features `{lag_1, lag_24, lag_48, lag_168, mean_24, mean_168, std_24, hour, day_of_week, horizon}`.
- `27` and `34` use 150 iterations, learning rate 0.08, and include `std_168` instead of `std_24`.
- `07` uses a rolling forecast over the test range; `27` evaluates 30 fixed 24-hour development windows.
- Older `results/tables/gradient_boosting_results.csv` is different from `baselines_MT_329_development_predictions.csv`, while [27's MT_329 output](/C:/Users/ayman/Desktop/School%20Stuff/MASTERS/ADVANCED%20AI/PROJECT/results/tables/baselines_MT_329_development_predictions.csv) is the newer all-client implementation.
- Canonical `scripts/run_baselines.py` has the newer 150-iteration, 0.08 learning-rate, 168-hour standard-deviation feature family and was shown to reproduce the first three established MT_329 development windows exactly in the prior smoke comparison.

This is not merely a result-rounding issue. It is consistent with multiple implementation differences: feature set, model hyperparameters, and evaluation protocol. The repository should preserve both result families and document this provenance. A full causal proof would require rerunning 07/27/canonical with controlled dependency and environment records.

### Test gaps before Stage 3

The existing 5-test suite passes but covers only:

- config loading;
- experiment ranges;
- MAE/RMSE;
- shape mismatch;
- cross-model actual mismatch.

Missing requested coverage includes:

- prepared data loading and timestamp/deduplication checks;
- selected-client consistency;
- chronological split/development/final boundaries;
- adapter residual-buffer update timing and no current-window residual use;
- prediction completeness and 24-hour/30-window counts;
- independent metric recalculation;
- bootstrap 1/3/7-day block resampling;
- seed 42 reproducibility;
- MT_329 and combined bootstrap input layouts;
- canonical and historical baseline equivalence/discrepancy documentation.

## Revised Stage 2 plan requiring approval

Recommended sequence before refactoring:

1. Add narrow, non-regenerating methodology tests/diagnostics for adapter buffer timing and chronological ranges.
2. Add bootstrap fixture tests for MT_329 separate files and combined remaining-client files; do not rewrite the script's research constants or sampling unless a demonstrated defect is found.
3. Compare 07, 27, 34, and canonical baseline settings and outputs side by side; preserve and label both families.
4. Complete 28/35 adapter trace and 35 residual update tests.
5. Run independent metric/completeness/alignment audits without overwriting canonical outputs.
6. Present a revised Stage 3 plan and obtain approval before moving, merging, renaming, or deleting any exploratory script.

No Stage 3 refactor is recommended yet.

## Stage 3 approved first implementation slice

After approval of the revised plan, an initial low-risk shared-utility slice was added without changing existing experiment scripts or outputs:

- `src/forecasting/adapters.py` provides a fixed-size completed-residual buffer.
- `src/forecasting/statistics.py` provides circular moving-block resampling.
- Tests now cover residual-buffer timing/bounds, bootstrap resampling length/reproducibility, and loading all six bootstrap client layouts.

The bootstrap test imports the existing `39_paired_block_bootstrap.py` and loads MT_329 plus the five combined-client layouts. At this stage, all six load as 720 aligned rows and pass the script's 30-window/24-hour checks. This confirms the existing MT_329/combined-file format handling with the current result files, rather than only a synthetic unit fixture.

The test suite in this slice contains 9 tests and passed. Existing experiment scripts and original result files were not changed or regenerated.

### Adapter development/final trace update

The all-client development adapter (`28_evaluate_adapters_all_clients.py`) and final adapter (`35_evaluate_adapters_final_all_clients.py`) have the same critical ordering:

1. Build completed residual history.
2. Fit/train or calculate corrections using that history.
3. Generate and store the current window's predictions.
4. Construct residual records from the now-complete window.
5. Append those records and trim history.

The development script obtains `actual` for the current window before Chronos forecast generation because both values come from the dataset, but it does not pass those actual values into Ridge/horizon-bias fitting or current-window correction. It uses them only to create residual records after saving the current predictions. The final script follows the same ordering and also adds completed development residuals before final-test adaptation.

The shared `ResidualBuffer` is consistent with this ordering, but it does not itself enforce “add only after forecast” in a calling script. That enforcement should remain an explicit runner invariant/test, not be hidden in a generic buffer API.

### Shared bootstrap resampler

`39_paired_block_bootstrap.py` now delegates its circular moving-block resampler to `src/forecasting/statistics.py`. The wrapper and shared implementation use the same RNG calls and modulo indexing. A seeded unit test compares wrapper output with shared output. The full 39 run was not executed because it writes the existing canonical/bootstrap result CSVs; preserving existing evidence takes priority until an explicit regenerated-output approval or a separate output path is used.

### Baseline shared-module extraction

Baseline feature construction and horizon-specific gradient-boosting training were extracted from `scripts/run_baselines.py` into `src/forecasting/baselines.py` without changing parameters. A three-window MT_329 smoke run after extraction reproduced the established MT_329 development file exactly for:

- timestamps;
- actual values;
- seasonal-naive predictions;
- gradient-boosting predictions.

Maximum absolute differences were 0.0 for all three prediction/actual sets. Smoke-run canonical CSV outputs were removed after comparison, so they do not remain as partial experimental evidence.

### Shared adapter utilities

Adapter residual feature construction and residual-record creation were extracted into `src/forecasting/adapters.py` without modifying existing adapter scripts or generated predictions. The utilities preserve:

- prediction level;
- 10/90 interval width;
- horizon;
- cyclic hour features;
- cyclic weekday features;
- actual-minus-prediction residual targets.

Tests now cover that a residual snapshot remains unchanged until the completed window is explicitly appended. Existing 28/35 scripts were not run or rewritten.

Shared Ridge and horizon-bias helper tests pass. A canonical adapter runner is the next implementation step, but should be constrained to existing Chronos/residual inputs or a clearly isolated experimental output because adapter final execution is expensive and 35 has significant Chronos-history generation.

An isolated MT_329 adapter runner was attempted using the exact script-19 source families (`chronos_historical_residuals.csv`, `chronos_test_forecasts_for_adapter.csv`, and `chronos_final_test_forecasts.csv`). It did not reproduce established Ridge or horizon-bias corrected predictions: window 1 Ridge estimated residual differed and the overall corrected-prediction maximum differences were substantial. Preserving stored `residual` columns did not resolve it. The runner was removed rather than presented as canonical. This discrepancy requires side-by-side debugging of feature DataFrames, residual history selection/tail semantics, and Ridge fit behavior before adapter consolidation.

The adapter discrepancy was resolved as a shared residual-record horizon bug: the shared builder assigned horizons continuously (49, 50, …) for arrays spanning multiple 24-hour windows instead of resetting to 1–24. Original 28/35 code creates records per 24-hour window, and script 19 feature DataFrames derive horizons from each current/training frame. After resetting horizons modulo 24, an isolated `scripts/run_adapters.py` MT_329 audit reproduced the established:

- Ridge timestamps exactly
- Ridge corrected predictions within approximately 2.27e-13
- Ridge estimated residual within approximately 8.39e-14
- Horizon-bias corrected predictions exactly
- Horizon-bias estimated residual exactly

The adapter runner remains MT_329-only and uses existing research inputs with isolated output. It is not a claim of coverage for the remaining five clients.

### Remaining-client adapter coverage boundary

The remaining five clients have combined/per-client Chronos final predictions and combined/per-client development adapter predictions, plus remaining-client final adapter outputs. However, no obvious per-client historical residual-source table is available for the canonical 28/35 residual-history initialization; `chronos_historical_residuals.csv` is not client-labelled and appears to be an MT_329 historical residual source. Script 35 generates initial 28-day residual histories through Chronos for each client and does not appear to consume a separate all-client historical residual table.

Therefore, an isolated remaining-client adapter audit would require Chronos reruns or provenance reconstruction, not just existing result-file reuse. That is outside the current low-risk audit step and should not claim equivalence until run in isolated output.

### Output safety

Canonical baseline and Chronos runners default to `.generated_baselines/` and `.generated_chronos/`. Script 39 now defaults to `.generated_bootstrap/` instead of overwriting `results/tables/`. Temporary/generated directories are ignored by Git.

### Data preparation runner

`scripts/prepare_data.py` is a canonical, isolated-capable replacement for the 24-script preparation logic. An isolated run produced 35,063 hourly observations for each of the six configured clients and reproduced existing processed CSV values exactly (0.0 maximum difference). An 18-test suite includes a repository-data smoke test and passed.

### Documentation update

README.md was expanded to cover the research objective, dataset and client set, 24-hour/30+30 window protocol, five models, adapter no-leakage rule, Windows setup, canonical runners, bootstrap interpretation, result locations, and the MT_329 baseline discrepancy. The setup code block was corrected so a new researcher can copy and execute it.

### Isolated bootstrap verification

`39_paired_block_bootstrap.py` now supports `FORECAST_INPUT_TABLES` and `FORECAST_OUTPUT_TABLES`, allowing a full run to read established inputs and write to a separate directory. A full 10,000-repetition, seed-42 run was performed to an isolated temporary folder.

The isolated output matched the existing bootstrap evidence exactly:

- `paired_bootstrap_overall_results.csv`: 24 rows; exact DataFrame equality
- `paired_bootstrap_client_results.csv`: 144 rows; exact DataFrame equality
- numeric columns had 0.0 observed differences

No existing bootstrap result was overwritten. The temporary output directory was removed after comparison.

### Canonical Chronos smoke runner

A canonical Chronos runner and shared Chronos forecast helpers were added. Their first isolated smoke run used MT_329, development phase, one 24-hour window, 672-hour context, CPU, and a separate temporary output directory.

The canonical smoke output matched the established `chronos2_initial_predictions.csv` timestamp sequence. Compared values differed only at stored floating-point/CSV precision:

- actual: approximately 4.84e-05 maximum difference
- median: approximately 2.71e-05
- lower 10: approximately 2.54e-05
- upper 90: approximately 3.81e-05

This is consistent with float32 canonical execution versus older rounded CSV values, but a definitive environment/version comparison should retain dependency and model provenance. Existing Chronos outputs were not overwritten or replaced.

### Shared completeness and documentation additions

Shared prediction-completeness validation now checks:

- required schemas;
- exact row counts;
- timestamp validity/missing values;
- duplicate timestamps;
- finite actual/prediction values;
- expected window count;
- exact 24-hour (or configured horizon) window sizes.

Tests cover complete and incomplete window frames. A 15-test suite passes.

`requirements.txt` was added as an alternative direct dependency list, and README instructions now cover baseline and Chronos canonical smoke/full runs for Windows PowerShell.

### Independent final metrics runner

`scripts/evaluate_results.py` reproduces the independent final-metric recalculation methodology with isolated output. A run to `.tmp_evaluation` produced 30 client/model rows and matched `results/tables/independently_recalculated_final_metrics.csv` exactly (MAE/RMSE maximum difference 0.0).

The runner supports separate input/output directories and does not overwrite the established independent recalculation file.
