# CPU training and validation results

Run: `20261115T141924-022616791c0241e98f3c3e56349634e7`; split: `split_1`.

Validation AP: **0.8582389**; trapezoidal PR-AUC: **0.8576873**.

One baseline candidate, `nu=0.05`; the export ends at configuration selection.

- `validation_summary.json`: metrics, convergence and kernel timings.
- `trials.csv`, `candidates.json`, `selection.json`: candidate results and selected settings.
- `events.jsonl`: training/validation events through selection.
- `settings.json`, `grids.json`, `configs/`: settings, package versions and source hashes.
- `scores/*-val.npz`: validation transaction IDs, labels and anomaly scores.

Both new splits ran concurrently; their elapsed timings reflect shared CPU use.
