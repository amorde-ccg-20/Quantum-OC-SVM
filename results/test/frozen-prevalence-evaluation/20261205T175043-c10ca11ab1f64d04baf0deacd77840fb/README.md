# Frozen-model fraud prevalence evaluation

Five detectors were evaluated across three splits at fraud rates of 10%, 15%, and 20%. The tests share a 110-transaction union. Each condition uses 100 rows, with precision@K measured at the fraud count for that condition.

The two quantum runs use their original frozen models with CPU scoring. The three C30 models use verified refits with the original training rows and validation-selected settings. The dataset verification records the re-encoded input and the checks against the original splits.

| File | Contents |
| --- | --- |
| [summary.csv](summary.csv) | Mean and sample standard deviation across splits |
| [per_instance.csv](per_instance.csv) | The 45 model, split, and prevalence results |
| [paired_per_split.csv](paired_per_split.csv) and [paired_summary.csv](paired_summary.csv) | Matched quantum and classical results |
| [comparison.png](comparison.png) | Plots by fraud prevalence |
| `scores/` | The five completed score runs with per-transaction scores and logs |
| `inputs/` | Condition manifests and dataset verification |

`SHA256SUMS` verifies the archived files.
