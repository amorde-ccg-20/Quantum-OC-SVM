from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
SEEDS = (0, 1, 2)                 # one seed per split -> 3 reproducible splits
N_TRAIN_LEGIT = 200
N_VAL_LEGIT, N_VAL_FRAUD = 500, 50
N_TEST_LEGIT, N_TEST_FRAUD = 500, 50

V_COLS = [f"V{i}" for i in range(1, 29)]
LABEL_COL = "Class"

DEFAULT_CSV = "data/creditcard.csv"
SPLIT_DIR = "artifacts/splits"
PREPROC_DIR = "artifacts/preprocessing"


# ----------------------------------------------------------------------------
# 1. Loading
# ----------------------------------------------------------------------------
def file_md5(path: str | os.PathLike) -> str:

    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw(csv_path: str = DEFAULT_CSV, download_if_missing: bool = True) -> pd.DataFrame:

    path = Path(csv_path)
    if not path.exists() and download_if_missing:
        path.parent.mkdir(parents=True, exist_ok=True)
        df = _download(path)
    else:
        df = pd.read_csv(path)

    expected = ["Time", *V_COLS, "Amount", LABEL_COL]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")
    df[LABEL_COL] = df[LABEL_COL].astype(int)
    df.index = pd.RangeIndex(len(df), name="row_id")
    return df


def _download(path: Path) -> pd.DataFrame:

    try:  
        import kagglehub
        folder = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
        df = pd.read_csv(Path(folder) / "creditcard.csv")
        df.to_csv(path, index=False)
        return df
    except Exception as e:  # noqa: BLE001
        print(f"[data_pipeline] kagglehub failed ({e}); trying OpenML...")

    from sklearn.datasets import fetch_openml  
    bunch = fetch_openml(data_id=1597, as_frame=True, parser="auto")
    df = bunch.frame.copy()
    df[LABEL_COL] = df[LABEL_COL].astype(str).str.strip("'").astype(int)
    df = df[["Time", *V_COLS, "Amount", LABEL_COL]]
    df.to_csv(path, index=False)
    return df


def inspect(df: pd.DataFrame) -> dict:

    n_dup = int(df.duplicated().sum())
    summary = {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "n_fraud": int(df[LABEL_COL].sum()),
        "n_legit": int((df[LABEL_COL] == 0).sum()),
        "fraud_rate_pct": round(100 * df[LABEL_COL].mean(), 4),
        "n_missing_values": int(df.isna().sum().sum()),
        "n_exact_duplicate_rows": n_dup,
        "amount_min_max": [float(df["Amount"].min()), float(df["Amount"].max())],
        "time_min_max": [float(df["Time"].min()), float(df["Time"].max())],
    }
    return summary


# ----------------------------------------------------------------------------
# 2. Splits
# ----------------------------------------------------------------------------
def make_split(df: pd.DataFrame, seed: int) -> dict[str, list[int]]:
  
    clean = df.drop_duplicates(subset=["Time", *V_COLS, "Amount", LABEL_COL])
    legit = clean.index[clean[LABEL_COL] == 0].to_numpy()
    fraud = clean.index[clean[LABEL_COL] == 1].to_numpy()

    n_legit_needed = N_TRAIN_LEGIT + N_VAL_LEGIT + N_TEST_LEGIT
    n_fraud_needed = N_VAL_FRAUD + N_TEST_FRAUD
    if len(legit) < n_legit_needed or len(fraud) < n_fraud_needed:
        raise ValueError("Not enough rows for the requested split sizes.")

    rng = np.random.default_rng(seed)
    legit_pick = rng.choice(legit, size=n_legit_needed, replace=False)
    fraud_pick = rng.choice(fraud, size=n_fraud_needed, replace=False)

    a, b = N_TRAIN_LEGIT, N_TRAIN_LEGIT + N_VAL_LEGIT
    split = {
        "train": sorted(legit_pick[:a].tolist()),
        "val": sorted(legit_pick[a:b].tolist() + fraud_pick[:N_VAL_FRAUD].tolist()),
        "test": sorted(legit_pick[b:].tolist() + fraud_pick[N_VAL_FRAUD:].tolist()),
    }
    _check_split(df, split)
    return split


def _check_split(df: pd.DataFrame, split: dict[str, list[int]]) -> None:
    tr, va, te = (set(split[k]) for k in ("train", "val", "test"))
    assert not (tr & va or tr & te or va & te), "partitions overlap"
    assert df.loc[split["train"], LABEL_COL].sum() == 0, "fraud in training set"
    assert df.loc[split["val"], LABEL_COL].sum() == N_VAL_FRAUD
    assert df.loc[split["test"], LABEL_COL].sum() == N_TEST_FRAUD
    assert len(va) == N_VAL_LEGIT + N_VAL_FRAUD and len(te) == N_TEST_LEGIT + N_TEST_FRAUD


def save_splits(df: pd.DataFrame, csv_path: str = DEFAULT_CSV,
                out_dir: str = SPLIT_DIR, seeds=SEEDS) -> list[dict]:

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    md5 = file_md5(csv_path) if Path(csv_path).exists() else None
    splits = []
    for i, seed in enumerate(seeds):
        split = make_split(df, seed)
        record = {
            "split_id": i,
            "seed": seed,
            "source_csv_md5": md5,
            "sizes": {k: len(v) for k, v in split.items()},
            "n_fraud": {k: int(df.loc[v, LABEL_COL].sum()) for k, v in split.items()},
            "indices": split,
        }
        with open(Path(out_dir) / f"split_{i}.json", "w") as f:
            json.dump(record, f, indent=1)
        splits.append(record)
    return splits


def load_split(split_id: int, split_dir: str = SPLIT_DIR) -> dict:
    with open(Path(split_dir) / f"split_{split_id}.json") as f:
        return json.load(f)


# ----------------------------------------------------------------------------
# 3. Preprocessing (fitted on training rows only)
# ----------------------------------------------------------------------------
@dataclass
class PreprocConfig:

    drop_time: bool = False
    log_amount: bool = True
    n_components: int | None = None
    feature_cols: list[str] = field(default_factory=list)  # filled at fit time


class Preprocessor:

    def __init__(self, config: PreprocConfig | None = None):
        self.config = config or PreprocConfig()
        self.scaler: StandardScaler | None = None
        self.pca: PCA | None = None

    def _columns(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = ([] if self.config.drop_time else ["Time"]) + V_COLS + ["Amount"]
        X = df[cols].astype(float).copy()
        if self.config.log_amount:
            X["Amount"] = np.log1p(X["Amount"])
        return X

    def fit(self, df_train: pd.DataFrame) -> "Preprocessor":
        if df_train[LABEL_COL].sum() != 0:
            raise ValueError("Preprocessing must be fitted on legitimate training rows only.")
        X = self._columns(df_train)
        self.config.feature_cols = list(X.columns)
        self.scaler = StandardScaler().fit(X.values)
        if self.config.n_components:
            self.pca = PCA(n_components=self.config.n_components, random_state=0)
            self.pca.fit(self.scaler.transform(X.values))
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        Z = self.scaler.transform(self._columns(df).values)
        return self.pca.transform(Z) if self.pca is not None else Z

    def fit_transform(self, df_train: pd.DataFrame) -> np.ndarray:
        return self.fit(df_train).transform(df_train)

    # ---- saving --------------------------------------------------------
    def to_dict(self) -> dict:
        d = {"config": asdict(self.config),
             "scaler_mean": self.scaler.mean_.tolist(),
             "scaler_scale": self.scaler.scale_.tolist()}
        if self.pca is not None:
            d["pca_components"] = self.pca.components_.tolist()
            d["pca_mean"] = self.pca.mean_.tolist()
            d["pca_explained_variance_ratio"] = self.pca.explained_variance_ratio_.tolist()
        return d

    def save(self, stem: str | os.PathLike) -> None:
        """Writes <stem>.json (human-readable) and <stem>.joblib (reloadable)."""
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        with open(stem.with_suffix(".json"), "w") as f:
            json.dump(self.to_dict(), f, indent=1)
        joblib.dump(self, stem.with_suffix(".joblib"))

    @staticmethod
    def load(stem: str | os.PathLike) -> "Preprocessor":
        return joblib.load(Path(stem).with_suffix(".joblib"))


def scale_to_angles(X_train: np.ndarray, X_other: np.ndarray, low: float = 0.0, high: float = np.pi) -> tuple[np.ndarray, np.ndarray]:

    lo, hi = X_train.min(axis=0), X_train.max(axis=0)
    span = np.where(hi - lo == 0, 1.0, hi - lo)
    f = lambda X: np.clip(low + (X - lo) / span * (high - low), low, high)  # noqa: E731
    return f(X_train), f(X_other)


# ----------------------------------------------------------------------------
# 4. One-call helper for every model
# ----------------------------------------------------------------------------
def get_split_arrays(df: pd.DataFrame, split_id: int,
                     config: PreprocConfig | None = None,
                     split_dir: str = SPLIT_DIR,
                     save_preproc_to: str | None = PREPROC_DIR) -> dict:
    
    split = load_split(split_id, split_dir)["indices"]
    tr, va, te = df.loc[split["train"]], df.loc[split["val"]], df.loc[split["test"]]

    config = PreprocConfig(**{k: v for k, v in asdict(config or PreprocConfig()).items()
                              if k != "feature_cols"})
    pre = Preprocessor(config).fit(tr)
    if save_preproc_to:
        k = config.n_components or "all"
        pre.save(Path(save_preproc_to) / f"preproc_split{split_id}_k{k}")

    return {
        "X_train": pre.transform(tr),
        "X_val": pre.transform(va), "y_val": va[LABEL_COL].to_numpy(),
        "X_test": pre.transform(te), "y_test": te[LABEL_COL].to_numpy(),
        "preprocessor": pre,
    }

EXPORT_DIR = "artifacts/preprocessed"


def feature_names(config: PreprocConfig | None = None) -> list[str]:
 
    config = config or PreprocConfig()
    if config.n_components:
        return [f"PC{i}" for i in range(1, config.n_components + 1)]
    return ([] if config.drop_time else ["Time"]) + V_COLS + ["Amount"]


def export_preprocessed(df: pd.DataFrame, config: PreprocConfig | None = None,
                        out_dir: str = EXPORT_DIR, split_dir: str = SPLIT_DIR,
                        make_zip: bool = True) -> Path:
   
    config = config or PreprocConfig()
    names = feature_names(config)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_splits = len(list(Path(split_dir).glob("split_*.json")))
    if n_splits == 0:
        raise FileNotFoundError("No saved splits found. Run save_splits(df) first.")

    for sid in range(n_splits):
        d = get_split_arrays(df, sid, config, split_dir=split_dir)
        assert d["preprocessor"].config.feature_cols == names or config.n_components
        rows = load_split(sid, split_dir)["indices"]
        part_dir = out / f"split_{sid}"
        part_dir.mkdir(exist_ok=True)

        X = {"train": d["X_train"], "val": d["X_val"], "test": d["X_test"]}
        y = {"train": np.zeros(len(rows["train"]), dtype=int),  # train is all legit
             "val": d["y_val"], "test": d["y_test"]}
        tr_ang, va_ang = scale_to_angles(X["train"], X["val"])
        _, te_ang = scale_to_angles(X["train"], X["test"])

        for part in ("train", "val", "test"):
            frame = pd.DataFrame(X[part], columns=names)
            frame.insert(0, "row_id", rows[part])
            frame[LABEL_COL] = y[part]
            frame.to_csv(part_dir / f"{part}.csv", index=False, float_format="%.8f")

        np.savez_compressed(
            part_dir / f"split_{sid}.npz",
            X_train=X["train"], y_train=y["train"], row_id_train=np.array(rows["train"]),
            X_val=X["val"], y_val=y["val"], row_id_val=np.array(rows["val"]),
            X_test=X["test"], y_test=y["test"], row_id_test=np.array(rows["test"]),
            X_train_angles=tr_ang, X_val_angles=va_ang, X_test_angles=te_ang,
            feature_names=np.array(names),
        )

    with open(out / "feature_names.json", "w") as f:
        json.dump({"n_features": len(names), "order": names}, f, indent=1)
    cfg = asdict(config)
    cfg.pop("feature_cols", None)
    with open(out / "preprocessing_config.json", "w") as f:
        json.dump({**cfg, "seeds": list(SEEDS),
                   "steps": ["log1p(Amount)" if config.log_amount else None,
                             "StandardScaler fitted on train only",
                             f"PCA({config.n_components}) fitted on train" if config.n_components else None],
                   "label": "Class: 1 = fraud (positive), 0 = legitimate",
                   "angles": "X_*_angles: min-max to [0, pi] using train min/max, clipped"},
                  f, indent=1)
    (out / "README.txt").write_text(
        f"Preprocessed splits for the quantum OC-SVM project ({n_splits} splits).\n"
        f"Features ({len(names)}), in this exact order: {', '.join(names)}\n"
        "Label column 'Class': 1 = fraud, 0 = legitimate. Training sets are all legitimate.\n"
        "row_id = row number in the original creditcard.csv (0-based, header excluded).\n\n"
        "Load in Python:\n"
        "  import numpy as np\n"
        "  d = np.load('split_0/split_0.npz')\n"
        "  X_train, X_val, y_val = d['X_train'], d['X_val'], d['y_val']\n"
        "  X_train_ang = d['X_train_angles']   # [0, pi], for rotation-angle encoding\n"
    )

    if make_zip:
        import shutil
        return Path(shutil.make_archive(str(out), "zip", root_dir=out))
    return out


if __name__ == "__main__":

    data = load_raw()
    print(json.dumps(inspect(data), indent=2))
    for rec in save_splits(data):
        print(f"split {rec['split_id']} (seed {rec['seed']}): sizes={rec['sizes']} fraud={rec['n_fraud']}")
    zip_path = export_preprocessed(data)
    print(f"Preprocessed splits written to {zip_path}")
