# Classical vs quantum comparison

Every model in the repository is scored by one code path: the classical detectors, the RBF OC-SVM variants and the quantum kernel OC-SVMs. This directory holds the script that builds the comparison and its outputs.

```bash
python comparison/compare_models.py        # about 45 s on a laptop CPU
```

The script needs numpy, pandas, scikit-learn and matplotlib. It does the following:

1. Loads the three fixed splits in `data/` and runs the integrity checks.
2. Copies the classical score files from `classical-baselines/results/scores/`.
3. Converts the quantum test scores (`results/test/`, `results/noisy-sim/`) and the three RBF OC-SVM variants (`rbf-baseline/artifacts/scores/`) to the shared score format. For each file it checks that the transaction ids and labels equal the shared split and that the recomputed average precision equals the value stored by the run that produced it. It raises an error otherwise.
4. Checks that the harness re-run of the RBF OC-SVM matches `rbf-baseline/` (the observed maximum difference in test AP is 1e-5).
5. Writes tables, paired bootstrap differences, the falsifier check and two figures to `results/`.

## Results

Test average precision (fraud = positive class), mean ± SD over the 3 splits. A random scorer gets 0.091 (the prevalence).

| Model | Test AP | Test ROC-AUC | Test P@50 |
|---|---|---|---|
| Mahalanobis (shrinkage) | 0.856 ± 0.044 | 0.947 ± 0.013 | 0.793 ± 0.064 |
| PCA reconstruction | 0.839 ± 0.073 | 0.946 ± 0.010 | 0.787 ± 0.095 |
| Autoencoder | 0.834 ± 0.024 | 0.945 ± 0.005 | 0.807 ± 0.058 |
| RBF OC-SVM (quantile, no Time, shared) | 0.822 ± 0.039 | 0.943 ± 0.009 | 0.787 ± 0.042 |
| Local Outlier Factor | 0.819 ± 0.033 | 0.935 ± 0.027 | 0.780 ± 0.053 |
| **Quantum Q0 (RY, no entanglement)** | **0.799 ± 0.029** | 0.923 ± 0.015 | 0.753 ± 0.064 |
| RBF OC-SVM (standard, shared) | 0.787 ± 0.019 | 0.942 ± 0.009 | 0.760 ± 0.053 |
| RBF OC-SVM (standard, per-split) | 0.775 ± 0.023 | 0.933 ± 0.011 | 0.773 ± 0.064 |
| kNN distance | 0.775 ± 0.031 | 0.936 ± 0.011 | 0.767 ± 0.076 |
| Quantum RY-RZZ (linear) | 0.768 ± 0.046 | 0.939 ± 0.005 | 0.713 ± 0.050 |
| Isolation Forest | 0.752 ± 0.012 | 0.934 ± 0.012 | 0.728 ± 0.042 |
| Quantum IQP-inspired | 0.719 ± 0.029 | 0.933 ± 0.006 | 0.700 ± 0.035 |
| Quantum Pauli [Z, XX], noisy simulation | 0.676 ± 0.045 | 0.928 ± 0.011 | 0.647 ± 0.046 |
| Quantum Pauli [Z, XX] | 0.673 ± 0.041 | 0.927 ± 0.011 | 0.647 ± 0.046 |
| Random scorer | 0.100 ± 0.006 | 0.496 ± 0.011 | 0.089 ± 0.002 |

The three RBF OC-SVM variants come from `rbf-baseline/`: standard scaling with a configuration selected per split; standard scaling with one configuration shared by all splits; and a quantile transform without the `Time` feature with one shared configuration (the variant with the best validation AP).

![Test average precision by model](results/figures/ap_summary_test.png)

![Precision-recall curves on the test splits](results/figures/pr_curves_test.png)

### How to read it

* **Differences below about 0.05 AP are within noise.** Each test split has 50 frauds, so a per-split 95% CI is about ±0.1 wide, and the three splits reuse some of the same frauds.
* **The unentangled Q0 map is the best quantum model.** Against the standard per-split RBF OC-SVM it is ahead by +0.024 AP, and the paired bootstrap CI includes 0 on every split. Against the best RBF variant (quantile transform, no `Time`) it is behind by 0.022, and the CI excludes 0 on 2 of 3 splits. Preprocessing alone moves the RBF OC-SVM from 0.787 to 0.822 AP.
* **Against Isolation Forest** Q0 is ahead on all 3 splits (ΔAP +0.058, +0.006, +0.050), but the CI excludes 0 on only one split.
* **The strongest classical models are ahead of every quantum model.** Mahalanobis, PCA reconstruction, the autoencoder, the tuned RBF OC-SVM and LOF all score higher than Q0. Q0 minus Autoencoder is −0.036 on average (CIs exclude 0 on 2 of 3 splits), and Q0 minus Mahalanobis is −0.057.
* **More expressive feature maps did not help.** RY-RZZ, IQP-inspired and Pauli [Z, XX] are all below Q0 on every split in mean AP, and the IQP and Pauli gaps to Q0 have CIs that exclude 0 on every split.
* **Depolarizing noise changes little.** The noisy simulation of the Pauli model differs from its noiseless result by +0.003 on average, well inside the CIs. The noise strengths are Qiskit channel parameters, not calibrated device error rates.

## Falsifier check

A quantum model establishes an advantage over a baseline only when its mean test AP exceeds the baseline's by more than one pooled standard deviation across splits. It is credited with an advantage only if that holds against every baseline in the set. Two sets are reported: the synopsis baselines (the per-split standard RBF OC-SVM and Isolation Forest), and all six baselines (the three RBF variants, Isolation Forest, the autoencoder and Mahalanobis).

| Quantum model | Beats the synopsis baselines | Beats all six baselines |
|---|---|---|
| Q0 (RY, no entanglement) | No | No |
| RY-RZZ (linear) | No | No |
| IQP-inspired | No | No |
| Pauli [Z, XX] | No | No |

Q0 clears the threshold only against Isolation Forest (+0.047 against a pooled SD of 0.022). Against the standard per-split RBF OC-SVM its margin is +0.024, below the pooled SD of 0.027. Per-baseline margins are in `results/tables/falsifier_detail.csv`.

## Outputs

| File | Content |
|---|---|
| `results/tables/summary_results.{csv,md}` | Mean ± SD over splits per model |
| `results/tables/per_split_results.csv` | One row per (model, split), with bootstrap CIs |
| `results/tables/pairwise_bootstrap.csv` | Paired stratified bootstrap ΔAP per split |
| `results/tables/falsifier_detail.csv`, `falsifier_verdict.csv` | Margin against each baseline, and the overall verdict |
| `results/figures/` | AP summary and PR curves on the test splits |
| `results/scores/` | All models' test scores in the shared format (high score = fraud), regenerated by the script |

## Notes on the metric and the data

* The metric is `sklearn.metrics.average_precision_score` with fraud as the positive class. The `test_pr_auc` field in the quantum `summary.json` files is a trapezoidal area and differs slightly; this comparison uses AP throughout.
* The converted quantum and RBF files hold test scores only, so the tables here have no validation column. Validation results for the quantum sweeps are in `results/validation/`, and for the classical baselines in `classical-baselines/results/`.
* The quantum rows are the frozen models in `results/test/` (configurations in `configs/test/`). Q0 is a fixed baseline map, and the other three maps were selected on validation data.
* The bootstrap resamples here differ from those in `rbf-baseline/artifacts/strong/`, so CIs agree only approximately.
