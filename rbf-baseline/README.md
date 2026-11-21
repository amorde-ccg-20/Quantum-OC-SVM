# Data pipeline and RBF-kernel OC-SVM baseline

## Files

| File | What it does |
|---|---|
| `data_pipeline.py` | Shared loading, splits and preprocessing used by **every** model. |
| `rbf_baseline.ipynb` | RBF-kernel One-Class SVM: grid search on validation, single test evaluation, per split. |
| `artifacts/results/` | Per-split results, summary, full 112-config grids for each split, run config. |
| `artifacts/splits/` | Split indices (row ids into `creditcard.csv`) for S1–S3. |
| `artifacts/preprocessing/` | Fitted preprocessing (scaler mean/std) per split, as JSON and joblib. |

## Dataset

ULB / Kaggle Credit Card Fraud (`creditcard.csv`, 284,807 transactions, 492 fraud).
Not stored in the repo (≈150 MB). `data_pipeline.load_raw()` downloads it via `kagglehub`,
or falls back to the OpenML mirror (id 1597). Or place it manually at `data/creditcard.csv`.

## Splits (S1–S3 = seeds 0, 1, 2)

| Partition | Legitimate | Fraud |
|---|---|---|
| Train | 200 | 0 |
| Validation | 500 | 50 |
| Test | 500 | 50 |

Exact duplicate rows are removed before sampling; partitions within a split are disjoint.
`python data_pipeline.py` regenerates identical splits in `artifacts/splits/split_{0,1,2}.json`
(row ids into `creditcard.csv`) and exports `artifacts/preprocessed.zip`.
The exported preprocessed splits are the files in the repository's top-level `data/` folder.

## Preprocessing (fitted on the 200 training rows only)

1. Keep all 30 features, in this order: `Time, V1, …, V28, Amount`
2. `Amount → log(1 + Amount)`
3. StandardScaler (train mean/std)
4. Quantum export only: min–max to `[0, π]` with train min/max; val/test values clipped.
   The RBF baseline uses the standardized features (no clipping).

Load a split in any model:

```python
import data_pipeline as dp
df = dp.load_raw("data/creditcard.csv")
d = dp.get_split_arrays(df, split_id=0)   # X_train, X_val, y_val, X_test, y_test
```

## RBF OC-SVM baseline

scikit-learn `OneClassSVM(kernel="rbf")`, trained on legitimate transactions only.
Fraud score = `-decision_function(x)`. Primary metric: average precision (AP).

Grid per split (7 × 16 = 112 configs), selected by validation AP, then scored once on test:

- ν ∈ {0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5}
- γ ∈ {scale} ∪ {10⁻⁶, 10⁻⁵·⁵, …, 10¹}

| Split | ν | γ | Val AP | Test AP |
|---|---|---|---|---|
| S1 | 0.01 | 1e-5 | 0.8634 | 0.7592 |
| S2 | 0.02 | 1e-1 | 0.8482 | 0.7648 |
| S3 | 0.50 | 1e-1 | 0.7239 | 0.8024 |
| **Mean ± SD** | | | **0.8118 ± 0.0765** | **0.7755 ± 0.0235** |

Random-scorer AP on these sets ≈ 0.091. Fit ≈ 3 ms; full grid ≈ 1 s per split (CPU).

## Reproduce

```bash
pip install numpy pandas scikit-learn matplotlib joblib kagglehub
cd rbf-baseline
python data_pipeline.py         
jupyter nbconvert --to notebook --execute rbf_baseline.ipynb
```
