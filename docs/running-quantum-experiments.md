# Running the quantum experiments

Use Python 3.12 or newer. Run these commands in PowerShell from the repository root. (On macOS or Linux use the equivalent `python -m venv .venv`, `source .venv/bin/activate` and `python -m ...` commands.)

## 1. Create the Python environment

Skip this step if `.venv` already exists.

```powershell
python -m venv .venv
```

## 2. Install the package

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
```

## 3. Select the experiment config

```powershell
$experimentConfig = "configs/validation/q0-baseline/cpu_run.yaml"
```

Use `configs/validation/q0-baseline/cpu_split_1.yaml` or `cpu_split_2.yaml` for the other baseline splits. All three use `test: false`: train and validate without evaluating test data.

For a new experiment, copy a config, edit it, then select it:

```powershell
Copy-Item configs/validation/q0-baseline/cpu_run.yaml configs/new_experiment.yaml
notepad configs/new_experiment.yaml
$experimentConfig = "configs/new_experiment.yaml"
```

## 4. Run the experiment

```powershell
.\.venv\Scripts\python.exe -m experiments.run --config $experimentConfig
```

## 5. Read the validation results

```powershell
$latestRun = Get-ChildItem .\runs -Directory | Sort-Object CreationTime -Descending | Select-Object -First 1
Import-Csv "$($latestRun.FullName)\trials.csv" | Format-Table split,nu,val_ap,val_pr_auc
Get-Content "$($latestRun.FullName)\summary.json"
```

## Saved files

- `runs/<run-id>/trials.csv`: validation AP and PR-AUC for each candidate.
- `runs/<run-id>/selection.json`: selected settings and mean validation metrics.
- `runs/<run-id>/summary.json`: selected model details, metrics and total runtime.
- `runs/<run-id>/events.jsonl`: stage logs, kernel timings and errors.
- `runs/<run-id>/scores/`: transaction IDs, labels and anomaly scores.
- `runs/<run-id>/model-*.joblib`: fitted SVM models.
- `cache/`: kernel matrices reused by matching runs.
- `results/`: results committed to Git.
- `results/validation/q0-baseline/cpu_validation_all_splits.json`: saved baseline validation summary across all three splits.

## Evaluating frozen models on the test splits

Configs in `configs/test/` bind a fitted model to its quantum settings and ordered training data. Evaluate them with:

```powershell
.\.venv\Scripts\python.exe -m experiments.run_test --config configs/test/q0-baseline-test.yaml
```

The `*-gpu.yaml` configs need a CUDA-enabled Qiskit Aer build; run `python -m experiments.gpu_preflight --config <config>` first to check the environment. On Linux, `./gpu-python.sh -m experiments.run_test --config <config>` activates `.venv` and puts the pip-installed CUDA libraries on `LD_LIBRARY_PATH` before running. The committed test results are in `results/test/`, and `comparison/compare_models.py` compares them with the classical baselines.
