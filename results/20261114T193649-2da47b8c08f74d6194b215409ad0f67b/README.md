# CPU training and validation results

Run: `20261114T193649-2da47b8c08f74d6194b215409ad0f67b`. Export ends at configuration selection.

Validation AP: **0.8380475** on `split_0`; one candidate, `nu=0.05`.

- `validation_summary.json`: validation AP, convergence and kernel timings.
- `trials.csv`: validation results and SVM fit/score times.
- `selection.json`, `candidates.json`: selected settings and candidate comparison.
- `events.jsonl`: training and validation events through selection.
- `settings.json`, `grids.json`, `configs/`: settings and software/source versions.
- `scores/*-val.npz`: validation IDs, labels and anomaly scores.

`settings.json` records the original training/validation settings. Its scope and paths were adjusted for this export.
