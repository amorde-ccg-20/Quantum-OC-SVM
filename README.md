# Quantum One-Class SVM for Credit-Card Fraud Detection

Does a quantum-kernel one-class SVM detect credit-card fraud better than strong classical anomaly detectors, when both are trained only on legitimate transactions and tuned under the same protocol?

This repository contains the quantum feature maps and fidelity kernels (simulated with Qiskit Aer), a one-class SVM on precomputed kernels, a set of classical baselines tuned as carefully as the quantum side, and one shared evaluation code path that scores every model identically.

## Headline result

Test average precision (AP, fraud = positive class), mean ± SD over 3 fixed splits. A random scorer gets 0.091.

| Model | Test AP |
|---|---|
| Mahalanobis (shrinkage) | 0.856 ± 0.044 |
| PCA reconstruction | 0.839 ± 0.073 |
| Autoencoder | 0.834 ± 0.024 |
| RBF OC-SVM (quantile transform, no `Time`, shared config) | 0.822 ± 0.039 |
| Local Outlier Factor | 0.819 ± 0.033 |
| **Quantum Q0 (RY angle encoding, no entanglement)** | **0.799 ± 0.029** |
| RBF OC-SVM (standard scaling, per-split config) | 0.775 ± 0.023 |
| Quantum RY-RZZ (linear entanglement) | 0.768 ± 0.046 |
| Isolation Forest | 0.752 ± 0.012 |
| Quantum IQP-inspired | 0.719 ± 0.029 |
| Quantum Pauli [Z, XX] | 0.673 ± 0.041 |

* The best quantum map is the simplest one (no entanglement). It is on par with the standard RBF OC-SVM and ahead of Isolation Forest, but behind the strongest classical detectors, including an RBF OC-SVM with better preprocessing.
* More expressive, entangling feature maps scored lower, not higher.
* With 50 frauds per test split, differences below about 0.05 AP are within noise. Under the project's falsifier (an advantage must exceed one pooled SD against every baseline), no quantum model establishes an advantage.

Full tables, paired bootstrap tests, figures and caveats: [`comparison/`](comparison/README.md).

## Experimental protocol

* **Data.** ULB / Kaggle Credit Card Fraud dataset (284,807 transactions, 492 frauds). Three fixed random splits (seeds 0, 1, 2). Each has 200 legitimate transactions for training, 500 legitimate + 50 fraud for validation, and 500 legitimate + 50 fraud for testing. The preprocessed splits are in [`data/`](data).
* **Preprocessing.** All 30 features, `log1p(Amount)`, standardization fitted on the training rows only. The quantum models use the angle copy of the features shipped with the splits: min-max scaling to [0, π] fitted on the training rows, with validation and test values clipped.
* **Training.** One-class: models see legitimate transactions only.
* **Tuning.** Hyperparameters are chosen on the validation partition only. The test partition is scored once, with the selected configuration.
* **Metric.** Average precision with fraud as the positive class (`sklearn.metrics.average_precision_score`), reported as mean ± SD (ddof = 1) over splits. ROC-AUC and precision@50 are secondary. Paired stratified bootstrap gives CIs for differences.

## Repository layout

| Path | Contents |
|---|---|
| [`quantum/`](quantum) | Feature maps, angle encoding, fidelity kernels, simulation backends (Qiskit Aer), configuration schema |
| [`classical/`](classical) | One-class SVM on precomputed kernel matrices, with AP and PR-AUC helpers |
| [`experiments/`](experiments) | `run` (validation sweeps), `run_test` (frozen models on test splits), CPU and GPU preflight checks |
| [`configs/`](configs) | YAML configs for the validation sweeps, frozen test runs and the noisy simulation |
| [`data/`](data) | Preprocessed splits (`split_{0,1,2}`) and preprocessing record |
| [`results/`](results) | Quantum validation sweeps (`validation/`), frozen test results (`test/`) and noisy simulation (`noisy-sim/`) |
| [`models/`](models) | Fitted OC-SVMs of the frozen test models |
| [`rbf-baseline/`](rbf-baseline) | Data pipeline and RBF-kernel OC-SVM baseline |
| [`classical-baselines/`](classical-baselines) | Isolation Forest, autoencoder and four more classical detectors, plus the shared evaluation code |
| [`comparison/`](comparison) | Classical vs quantum comparison built through the shared evaluation code |
| [`docs/`](docs) | How to run the quantum experiments |
| [`utils/`](utils) | Config, cache and logging helpers |

## Quantum models

All models use 30 features on 30 qubits with a fidelity kernel $K(x, x') = |\langle\phi(x)|\phi(x')\rangle|^2$ from exact simulation (matrix-product-state or tensor-network backends), and an OC-SVM with ν = 0.05.

| Model | Feature map |
|---|---|
| Q0 | RY rotation per feature, no entanglement |
| RY-RZZ | RY rotations followed by linear RZZ entanglement |
| IQP-inspired | Hadamard, RZ and linear RZZ, 2 repetitions |
| Pauli [Z, XX] | Pauli feature map with Z and XX terms, linear entanglement |

The validation sweeps that led to these choices (encoding bandwidth, RZZ topology, IQP repetitions, Pauli map comparison) are under [`results/validation/`](results/validation). The noisy simulation applies depolarizing noise to the frozen Pauli models at test time only.

## Classical baselines

| Model | Notes |
|---|---|
| Isolation Forest | 90 configurations, 5 seeds |
| Autoencoder (PyTorch) | 80 configurations, 5 seeds |
| PCA reconstruction, Mahalanobis (shrinkage), k-NN distance, Local Outlier Factor | 11 to 20 configurations each |
| RBF OC-SVM | 112-configuration grid in `rbf-baseline/` with three variants (standard per-split, standard shared, quantile transform without `Time`); also re-run on a 55-configuration grid in the shared harness |

Details and per-split selected hyperparameters: [`classical-baselines/`](classical-baselines/README.md).

## Reproducing the results

Python 3.12 or newer.

```bash
# quantum + SVM packages (Qiskit, Aer, scikit-learn, pydantic)
pip install -e .

# classical baselines (adds PyTorch)
pip install -r classical-baselines/requirements.txt

# rebuild the classical-vs-quantum comparison from the committed scores
python comparison/compare_models.py

# re-run the classical baselines from scratch (about 15 minutes)
python classical-baselines/baselines.py --force
```

Running the quantum experiments (validation sweeps, frozen test runs, GPU runs) is described in [`docs/running-quantum-experiments.md`](docs/running-quantum-experiments.md). `requirements.txt` pins the full environment used for development, including Jupyter. Among the frozen test models, the Pauli models used a GPU tensor-network backend and the others ran on CPU.

## Limitations

* **Small test sets.** 50 frauds per test split gives per-split 95% CIs of about ±0.1 AP. Do not read small gaps as real.
* **Dependent splits.** The three splits draw from the same 492 frauds and share some fraud rows, so the SD over splits understates the true uncertainty.
* **Simulation only.** All quantum results are noiseless exact simulation, except the explicitly noisy run, whose noise strengths are Qiskit channel parameters rather than calibrated device error rates.
* **Subsampled training.** Models train on 200 legitimate transactions per split, which is far below the size of the full dataset.
* **Validation labels.** Tuning uses validation fraud labels for every model alike.

## Data

The raw dataset is not included (about 150 MB). `rbf-baseline/data_pipeline.py` downloads it with `kagglehub` or from the OpenML mirror (id 1597) and regenerates the splits in `data/`. The dataset is released by the ULB Machine Learning Group under the [Database Contents License](https://opendatacommons.org/licenses/dbcl/1-0/).
