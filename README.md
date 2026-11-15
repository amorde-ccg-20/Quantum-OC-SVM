# Run the quantum experiment

Use Python 3.12 or newer. Run these commands in PowerShell from the repository root.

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
$experimentConfig = "configs/cpu_run.yaml"
```

Use `configs/cpu_split_1.yaml` or `configs/cpu_split_2.yaml` for the other baseline splits. All three use `test: false`: train and validate without evaluating test data.

For a new experiment, copy a config, edit it, then select it:

```powershell
Copy-Item configs/cpu_run.yaml configs/new_experiment.yaml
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
- `results/cpu_validation_all_splits.json`: saved baseline validation summary across all three splits.
