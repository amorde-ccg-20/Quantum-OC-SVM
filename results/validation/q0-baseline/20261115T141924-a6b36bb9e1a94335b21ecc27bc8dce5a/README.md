# CPU training and validation results

Run: `20261115T141924-a6b36bb9e1a94335b21ecc27bc8dce5a`; split: `split_2`.

Validation AP: **0.7334365**; trapezoidal PR-AUC: **0.7298142**.

One baseline candidate, `nu=0.05`; the export ends at configuration selection.

- `validation_summary.json`: metrics, convergence and kernel timings.
- `trials.csv`, `candidates.json`, `selection.json`: candidate results and selected settings.
- `events.jsonl`: training/validation events through selection.
- `settings.json`, `grids.json`, `configs/`: settings, package versions and source hashes.
- `scores/*-val.npz`: validation transaction IDs, labels and anomaly scores.

Both new splits ran concurrently; their elapsed timings reflect shared CPU use.
