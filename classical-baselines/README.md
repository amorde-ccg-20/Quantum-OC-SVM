# Classical baselines and shared evaluation

Classical anomaly detectors for credit-card fraud, tuned with the same protocol as the quantum models, plus the evaluation code (`evaluation.py`) that scores every model in this repository.

The baselines are Isolation Forest and a neural-network autoencoder, and four further detectors: PCA reconstruction, Mahalanobis distance with covariance shrinkage, k-NN distance and Local Outlier Factor. A re-run of the RBF OC-SVM and a random scorer are also included so that every number comes from the same code. The tuned RBF OC-SVM variants live in `../rbf-baseline/`.

Everything trains on the 200 legitimate training transactions of the three fixed splits in [`../data/`](../data), tunes on the validation partition only, scores the test partition once, and reports fraud-positive average precision (AP, also called PR-AUC in this project).

## Results (test AP, mean ± SD over 3 splits)

| Model | Val AP | Test AP | Test ROC-AUC | #configs |
|---|---|---|---|---|
| Mahalanobis (shrinkage) | 0.871 ± 0.030 | 0.856 ± 0.044 | 0.947 ± 0.013 | 11 |
| PCA reconstruction | 0.855 ± 0.034 | 0.839 ± 0.073 | 0.946 ± 0.010 | 14 |
| **Autoencoder** | 0.835 ± 0.085 | 0.834 ± 0.024 | 0.945 ± 0.005 | 80 |
| Local Outlier Factor | 0.830 ± 0.073 | 0.819 ± 0.033 | 0.935 ± 0.027 | 20 |
| RBF OC-SVM (re-run) | 0.812 ± 0.076 | 0.775 ± 0.023 | 0.933 ± 0.011 | 55 |
| kNN distance | 0.792 ± 0.088 | 0.775 ± 0.031 | 0.936 ± 0.011 | 20 |
| **Isolation Forest** | 0.807 ± 0.047 | 0.752 ± 0.012 | 0.934 ± 0.012 | 90 |
| Random scorer (floor) | 0.099 ± 0.003 | 0.100 ± 0.006 | 0.496 ± 0.011 | 1 |

Prevalence is 0.091 (50 frauds in 550 rows), which is the AP of a random scorer. Each test set has only 50 frauds, so per-split 95% CIs are about ±0.1, and the top four models are statistically indistinguishable. Paired bootstrap tests, robustness checks and caveats are in `classical_baselines.ipynb` (sections 6-12). The classical-versus-quantum comparison is in [`../comparison/`](../comparison).

## Contents

| Path | Description |
|---|---|
| `classical_baselines.ipynb` | Executed notebook: data checks, models, tuning, results, paired tests, robustness checks, sanity checks, findings |
| `evaluation.py` | Shared evaluation code: metrics, PR curves, bootstrap CIs, summary tables, falsifier check, shared score-file format |
| `baselines.py` | Model implementations, tuning, final scoring and report generation. `python baselines.py` runs everything |
| `requirements.txt` | Pinned versions the committed results were produced with |
| `results/scores/` | Per-transaction anomaly scores, one `.npz` per (model, split); high score = fraud |
| `results/configs/` | Searched grid and selected configuration per model and split, with runtimes |
| `results/tuning/` | Validation AP of every configuration tried |
| `results/tables/` | `summary_results.{csv,md,tex}`, `per_split_results.csv`, `pairwise_bootstrap.csv`, `global_config_robustness.csv`, `feature_signal.csv` |
| `results/figures/` | PR curves (test, validation, all models), AP summary, validation vs test, tuning sensitivity |

## Setup and reproduction

```bash
# from the repository root
uv pip install -r classical-baselines/requirements.txt     # or: pip install -r ...
cd classical-baselines

python baselines.py            # uses cached results/ if present
python baselines.py --force    # re-tunes everything from scratch (about 15 min, mostly the autoencoder)
```

Seeds are fixed: models use seeds 0-4, the bootstrap uses seed 12345, and the data splits are the fixed files in `data/`. Re-running gives identical scores (checked in notebook section 10). To re-execute the notebook, open it in Jupyter and run all cells.

Everything runs on the CPU (single thread); the models are small enough that a GPU gives no benefit.

| To reproduce | Run / open |
|---|---|
| Main results table (`summary_results.*`) | `python baselines.py`, or notebook section 6 |
| PR-curve figures | `results/figures/pr_curves_*.png`, notebook section 6 |
| Paired comparisons | notebook section 7, writes `results/tables/pairwise_bootstrap.csv` |
| Global-config robustness | notebook section 8, writes `results/tables/global_config_robustness.csv` |
| Feature-signal table | notebook section 9, writes `results/tables/feature_signal.csv` |

## Protocol (identical for every model)

1. Train on the 200 legitimate training transactions only.
2. Tune on the validation partition only (550 rows, 50 frauds). The test partition is not an argument of `tune()`.
3. Choose one configuration per split by best validation AP (ties: first in grid). Stochastic models use 5 seeds, and the reported AP is the mean of per-seed AP.
4. Score the test partition once with the chosen configuration.
5. Report the sample SD (ddof = 1) over the 3 splits, plus stratified-bootstrap CIs and paired bootstrap differences.
6. A search-edge check flags winners at the boundary of a grid (notebook section 5).

Inputs are the preprocessed features in `data/` (`log1p(Amount)`, then standardization fitted on the training rows). The baselines add no further scaling or clipping.

## Adding a model to the shared evaluation

Write one file per (model, split) with `evaluation.save_scores`. The model then appears in the combined table, PR-curve figures and falsifier check.

```python
import evaluation as ev                         # run from classical-baselines/

sp = ev.load_split(0)                           # same data for every model
val_scores = ev.to_fraud_score(model.decision_function(X_val))    # HIGH = FRAUD (negate sklearn scores)
test_scores = ev.to_fraud_score(model.decision_function(X_test))  # omit until the configuration is final
ev.save_scores("my_model", 0, val_scores, test_scores,
               val_row_id=sp.row_id_val, test_row_id=sp.row_id_test,   # checked against the shared split
               fit_seconds=..., score_seconds=..., n_configs=..., config={"setting": "..."})
```

Rules: (1) fraud is class 1 and a higher score means more fraud-like; (2) shapes are `(550,)`, or `(n_seeds, 550)` if several seeds were run; (3) `val_scores` and `test_scores` are each optional, and the row-id check fails loudly if the rows are in a different order.

```python
ps = ev.per_split_table(ev.load_all_splits()); print(ev.pretty_summary(ev.summary_table(ps)))
print(ev.falsifier_verdict(ps, "my_model", ("rbf_ocsvm_ref", "iforest")))   # synopsis falsifier
print(ev.falsifier_verdict(ps, "my_model", ("rbf_ocsvm_ref", "iforest", "autoencoder", "mahalanobis")))  # stricter
```

Quantum test scores in `results/test/` use a different file layout; `comparison/compare_models.py` converts them.

## Known limitations

* 50 frauds per test split means wide CIs; do not claim differences below about 0.05 AP.
* The three splits share fraud rows, so the SD over splits understates the true uncertainty.
* Tuning uses validation fraud labels for every model alike.
* The RBF OC-SVM here is a re-run of the standard-preprocessing, per-split baseline in `rbf-baseline/` on a coarser grid (55 configurations against 112). Both reach the same test AP on every split (to within 0.0001). `rbf-baseline/` also has two stronger variants, which `comparison/compare_models.py` includes.
* Baselines use all 30 features. If a quantum model uses fewer qubits, re-run the baselines on the same features.
