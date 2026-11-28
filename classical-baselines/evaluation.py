"""
evaluation.py -- shared evaluation utilities for the quantum OC-SVM project.

Every model in the repository (classical baselines, RBF OC-SVM and the quantum
kernels) is scored through this module, so every reported number is computed the
same way.

CONVENTIONS (read these once, they are the whole contract)
----------------------------------------------------------
1. Fraud is the positive class (label 1).  Legitimate transactions are 0.
2. A *score* is a fraud score: HIGHER = MORE ANOMALOUS = MORE FRAUD-LIKE.
   scikit-learn's ``decision_function`` / ``score_samples`` go the other way
   (high = normal), so negate them -- use :func:`to_fraud_score`.
3. The primary metric is average precision (AP), which is the area under the
   fraud-positive precision-recall curve computed WITHOUT linear interpolation
   (sklearn.metrics.average_precision_score).  "PR-AUC" and "AP" in the
   project documents both mean this number.  Do not mix in trapezoidal
   ``auc(recall, precision)``: it is optimistic and not comparable.
4. Spread across the three splits is the sample standard deviation (ddof=1).
5. A random scorer gets AP ~= prevalence (50/550 = 0.091 here), NOT 0.5.

SHARED SCORE FILE (how any model plugs into the combined table)
---------------------------------------------------------------
Write one file per (model, split) with :func:`save_scores`::

    results/scores/<model_key>__split<k>.npz
        val_scores   (n_val,)  or (n_seeds, n_val)    optional, fraud scores, high = fraud
        test_scores  (n_test,) or (n_seeds, n_test)   optional until the test split is scored
        val_row_id, test_row_id                       optional, checked if present
        fit_seconds, score_seconds, tune_seconds      optional runtime metadata
        n_configs                                     optional, # configs tried
        config_json                                   optional, chosen settings

Any model key is accepted; ``per_split_table`` discovers all files in the scores
directory automatically. ``comparison/compare_models.py`` uses this format to put the
classical, RBF and quantum models in one table.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_cache"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# --------------------------------------------------------------------------- #
# Paths and constants
# --------------------------------------------------------------------------- #
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = HERE / "results"
SCORES_DIR = RESULTS_DIR / "scores"
TUNING_DIR = RESULTS_DIR / "tuning"
CONFIG_DIR = RESULTS_DIR / "configs"
TABLES_DIR = RESULTS_DIR / "tables"
FIG_DIR = RESULTS_DIR / "figures"

N_SPLITS = 3
SD_DDOF = 1          # sample SD across splits
BOOT_N = 2000        # bootstrap resamples
BOOT_SEED = 12345    # fixed -> CIs are reproducible

MODEL_LABELS = {
    "iforest": "Isolation Forest",
    "autoencoder": "Autoencoder",
    "pca_recon": "PCA reconstruction",
    "mahalanobis": "Mahalanobis (shrinkage)",
    "knn": "kNN distance",
    "lof": "Local Outlier Factor",
    "rbf_ocsvm_ref": "RBF OC-SVM (re-run)",
    "rbf_ocsvm": "RBF OC-SVM",
    "rbf_paper": "RBF OC-SVM (standard, per-split)",
    "rbf_shared": "RBF OC-SVM (standard, shared)",
    "rbf_tuned": "RBF OC-SVM (quantile, no Time, shared)",
    "quantum_ocsvm": "Quantum OC-SVM",
    "q0": "Quantum Q0 (RY, no entanglement)",
    "rzz": "Quantum RY-RZZ (linear)",
    "iqp": "Quantum IQP-inspired",
    "iqp_trainable": "Quantum IQP (trainable weights)",
    "realamp": "Quantum RealAmplitudes",
    "pauli": "Quantum Pauli [Z, XX]",
    "pauli_noisy": "Quantum Pauli [Z, XX], noisy simulation",
    "random": "Random scorer",
}
MODEL_COLORS = {
    "iforest": "#1f77b4",
    "autoencoder": "#d62728",
    "pca_recon": "#8c564b",
    "mahalanobis": "#9467bd",
    "knn": "#2ca02c",
    "lof": "#bcbd22",
    "rbf_ocsvm_ref": "#7f7f7f",
    "rbf_ocsvm": "#7f7f7f",
    "rbf_paper": "#7f7f7f",
    "rbf_shared": "#4d4d4d",
    "rbf_tuned": "#0d1b6e",
    "quantum_ocsvm": "#ff7f0e",
    "q0": "#ff7f0e",
    "rzz": "#e377c2",
    "iqp": "#17becf",
    "iqp_trainable": "#008c95",
    "realamp": "#ef6c00",
    "pauli": "#4a148c",
    "pauli_noisy": "#ba68c8",
    "random": "#c7c7c7",
}


def label_of(key: str) -> str:
    return MODEL_LABELS.get(key, key)


# --------------------------------------------------------------------------- #
# Data loading and integrity checks
# --------------------------------------------------------------------------- #
@dataclass
class Split:
    """One of the three fixed splits in ``data/``."""

    index: int
    X_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    row_id_train: np.ndarray
    row_id_val: np.ndarray
    row_id_test: np.ndarray
    X_train_angles: np.ndarray
    X_val_angles: np.ndarray
    X_test_angles: np.ndarray
    feature_names: list

    @property
    def prevalence_val(self) -> float:
        return float(self.y_val.mean())

    @property
    def prevalence_test(self) -> float:
        return float(self.y_test.mean())


def load_split(index: int, data_dir: Path = DATA_DIR) -> Split:
    d = np.load(Path(data_dir) / f"split_{index}" / f"split_{index}.npz")
    return Split(
        index=index,
        X_train=d["X_train"], X_val=d["X_val"], y_val=d["y_val"],
        X_test=d["X_test"], y_test=d["y_test"],
        row_id_train=d["row_id_train"], row_id_val=d["row_id_val"],
        row_id_test=d["row_id_test"],
        X_train_angles=d["X_train_angles"], X_val_angles=d["X_val_angles"],
        X_test_angles=d["X_test_angles"],
        feature_names=[str(f) for f in d["feature_names"]],
    )


def load_all_splits(n_splits: int = N_SPLITS) -> list[Split]:
    return [load_split(i) for i in range(n_splits)]


def check_splits(splits: list[Split]) -> pd.DataFrame:
    """Integrity checks on the data every model relies on. Raises on failure."""
    rows = []
    for s in splits:
        y_train = np.load(DATA_DIR / f"split_{s.index}" / f"split_{s.index}.npz")["y_train"]
        tr, va, te = set(s.row_id_train), set(s.row_id_val), set(s.row_id_test)
        checks = {
            "split": s.index,
            "n_train": len(s.X_train),
            "n_val (legit+fraud)": f"{int((s.y_val == 0).sum())}+{int(s.y_val.sum())}",
            "n_test (legit+fraud)": f"{int((s.y_test == 0).sum())}+{int(s.y_test.sum())}",
            "train all legitimate": bool(y_train.sum() == 0),
            "train/val/test disjoint": not (tr & va or tr & te or va & te),
            "n_features": s.X_train.shape[1],
            "no NaN/inf": bool(np.isfinite(s.X_train).all() and np.isfinite(s.X_val).all()
                               and np.isfinite(s.X_test).all()),
            "train mean~0, std~1": bool(abs(s.X_train.mean(0)).max() < 1e-6
                                        and np.allclose(s.X_train.std(0), 1.0, atol=1e-6)),
            "prevalence val": round(s.prevalence_val, 4),
            "prevalence test": round(s.prevalence_test, 4),
        }
        for k in ("train all legitimate", "train/val/test disjoint", "no NaN/inf",
                  "train mean~0, std~1"):
            if not checks[k]:
                raise AssertionError(f"split {s.index}: check failed -> {k}")
        rows.append(checks)
    return pd.DataFrame(rows).set_index("split")


def fraud_overlap_between_splits(splits: list[Split]) -> dict:
    """The three splits are drawn from the same 492 frauds, so they are not independent."""
    pools = [set(s.row_id_val[s.y_val == 1]) | set(s.row_id_test[s.y_test == 1]) for s in splits]
    union = set().union(*pools)
    return {
        "fraud rows per split (val+test)": [len(p) for p in pools],
        "unique fraud rows across all splits": len(union),
        "fraud slots (sum over splits)": sum(len(p) for p in pools),
    }


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def to_fraud_score(x) -> np.ndarray:
    """Convert a 'high = normal' quantity (decision_function, score_samples) to a fraud score."""
    return -np.asarray(x, dtype=float)


def average_precision(y, scores) -> float:
    """Fraud-positive average precision (= project 'PR-AUC')."""
    return float(average_precision_score(np.asarray(y), np.asarray(scores, dtype=float)))


def precision_at_k(y, scores, k: int | None = None) -> float:
    """Precision among the k highest-scored transactions (default k = #frauds)."""
    y = np.asarray(y)
    k = int(y.sum()) if k is None else k
    top = np.argsort(-np.asarray(scores, dtype=float), kind="stable")[:k]
    return float(y[top].mean())


def metrics(y, scores) -> dict:
    """Primary and secondary metrics for ONE score vector."""
    y = np.asarray(y)
    return {
        "ap": average_precision(y, scores),
        "roc_auc": float(roc_auc_score(y, scores)),
        "p_at_k": precision_at_k(y, scores),
        "prevalence": float(y.mean()),
    }


def pr_curve(y, scores):
    """(precision, recall) arrays, fraud positive."""
    p, r, _ = precision_recall_curve(np.asarray(y), np.asarray(scores, dtype=float))
    return p, r


def _as_2d(scores) -> np.ndarray:
    a = np.asarray(scores, dtype=float)
    return a[None, :] if a.ndim == 1 else a


def seed_mean_metrics(y, scores) -> dict:
    """Metrics for (n,) or (n_seeds, n) scores: mean over seeds (+ SD over seeds)."""
    arr = _as_2d(scores)
    per = [metrics(y, row) for row in arr]
    out = {k: float(np.mean([m[k] for m in per])) for k in per[0]}
    out["ap_seed_sd"] = float(np.std([m["ap"] for m in per], ddof=1)) if len(per) > 1 else 0.0
    out["n_seeds"] = len(per)
    return out


def mean_score(scores) -> np.ndarray:
    """Seed-averaged score vector (used only for plotting PR curves / saving)."""
    return _as_2d(scores).mean(axis=0)


def summarise(values) -> tuple[float, float]:
    """mean and sample SD (ddof=1) across splits."""
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=SD_DDOF)) if len(v) > 1 else 0.0


# --------------------------------------------------------------------------- #
# Uncertainty: stratified bootstrap and paired comparisons
# --------------------------------------------------------------------------- #
def _strat_resamples(y, n_boot, seed):
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for _ in range(n_boot):
        yield np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def bootstrap_ap(y, scores, n_boot: int = BOOT_N, seed: int = BOOT_SEED, alpha: float = 0.05):
    """Stratified-bootstrap CI for AP on a fixed test set (resample frauds and legit separately)."""
    y, s = np.asarray(y), np.asarray(scores, dtype=float)
    vals = np.array([average_precision_score(y[i], s[i]) for i in _strat_resamples(y, n_boot, seed)])
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def paired_bootstrap_diff(y, scores_a, scores_b, n_boot: int = BOOT_N,
                          seed: int = BOOT_SEED, alpha: float = 0.05) -> dict:
    """AP(a) - AP(b) on the same transactions. Same resamples for both -> paired."""
    y = np.asarray(y)
    a, b = np.asarray(scores_a, float), np.asarray(scores_b, float)
    d = np.array([average_precision_score(y[i], a[i]) - average_precision_score(y[i], b[i])
                  for i in _strat_resamples(y, n_boot, seed)])
    return {
        "delta_ap": average_precision(y, a) - average_precision(y, b),
        "ci_lo": float(np.quantile(d, alpha / 2)),
        "ci_hi": float(np.quantile(d, 1 - alpha / 2)),
        "p_delta_le_0": float((d <= 0).mean()),
    }


# --------------------------------------------------------------------------- #
# Timing
# --------------------------------------------------------------------------- #
@contextmanager
def timer():
    """with timer() as t: ...; then t['seconds']"""
    box = {"seconds": float("nan")}
    t0 = perf_counter()
    try:
        yield box
    finally:
        box["seconds"] = perf_counter() - t0


# --------------------------------------------------------------------------- #
# Shared score files
# --------------------------------------------------------------------------- #
def score_path(model_key: str, split: int, scores_dir: Path = SCORES_DIR) -> Path:
    return Path(scores_dir) / f"{model_key}__split{split}.npz"


def save_scores(model_key: str, split: int, val_scores=None, test_scores=None, *,
                val_row_id=None, test_row_id=None, fit_seconds=None, score_seconds=None,
                tune_seconds=None, n_configs=None, config=None,
                scores_dir: Path = SCORES_DIR) -> Path:
    """Write the shared per-(model, split) score file. HIGH score = FRAUD."""
    Path(scores_dir).mkdir(parents=True, exist_ok=True)
    payload = {}
    if val_scores is not None:
        payload["val_scores"] = np.asarray(val_scores, dtype=float)
    if test_scores is not None:
        payload["test_scores"] = np.asarray(test_scores, dtype=float)
    for k, v in (("val_row_id", val_row_id), ("test_row_id", test_row_id)):
        if v is not None:
            payload[k] = np.asarray(v)
    for k, v in (("fit_seconds", fit_seconds), ("score_seconds", score_seconds),
                 ("tune_seconds", tune_seconds), ("n_configs", n_configs)):
        if v is not None:
            payload[k] = np.asarray(v, dtype=float)
    if config is not None:
        payload["config_json"] = np.asarray(json.dumps(config, default=str))
    path = score_path(model_key, split, scores_dir)
    np.savez_compressed(path, **payload)
    return path


def load_scores(model_key: str, split: int, scores_dir: Path = SCORES_DIR) -> dict:
    d = np.load(score_path(model_key, split, scores_dir), allow_pickle=False)
    out = {k: d[k] for k in d.files}
    if "config_json" in out:
        out["config"] = json.loads(str(out["config_json"]))
    return out


def discover_models(scores_dir: Path = SCORES_DIR) -> list[str]:
    keys = {m.group(1) for p in Path(scores_dir).glob("*__split*.npz")
            if (m := re.match(r"(.+)__split\d+\.npz", p.name))}
    return sorted(keys)


# --------------------------------------------------------------------------- #
# Results tables
# --------------------------------------------------------------------------- #
def _eval_one(model_key, split_obj: Split, scores_dir) -> dict | None:
    path = score_path(model_key, split_obj.index, scores_dir)
    if not path.exists():
        return None
    d = load_scores(model_key, split_obj.index, scores_dir)
    for name, ids in (("val_row_id", split_obj.row_id_val), ("test_row_id", split_obj.row_id_test)):
        if name in d and not np.array_equal(d[name], ids):
            raise ValueError(f"{model_key} split {split_obj.index}: {name} does not match the shared split")
    row = {"model": model_key, "label": label_of(model_key), "split": split_obj.index}
    if "val_scores" in d:
        v = seed_mean_metrics(split_obj.y_val, d["val_scores"])
        row.update(val_ap=v["ap"], val_ap_seed_sd=v["ap_seed_sd"], val_roc_auc=v["roc_auc"])
    if "test_scores" in d:
        t = seed_mean_metrics(split_obj.y_test, d["test_scores"])
        lo, hi = bootstrap_ap(split_obj.y_test, mean_score(d["test_scores"]))
        row.update(test_ap=t["ap"], test_ap_seed_sd=t["ap_seed_sd"], test_roc_auc=t["roc_auc"],
                   test_p_at_50=t["p_at_k"], test_ap_ci_lo=lo, test_ap_ci_hi=hi,
                   test_prevalence=t["prevalence"])
    for k in ("fit_seconds", "score_seconds", "tune_seconds", "n_configs"):
        if k in d:
            row[k] = float(d[k])
    return row


def per_split_table(splits: list[Split], model_keys=None, scores_dir: Path = SCORES_DIR) -> pd.DataFrame:
    """Long table: one row per (model, split)."""
    keys = model_keys or discover_models(scores_dir)
    rows = [r for k in keys for s in splits if (r := _eval_one(k, s, scores_dir)) is not None]
    return pd.DataFrame(rows)


def summary_table(per_split: pd.DataFrame) -> pd.DataFrame:
    """One row per model: mean +/- SD across splits (SD uses ddof=1)."""
    out = []
    for key, g in per_split.groupby("model", sort=False):
        row = {"model": key, "label": label_of(key), "n_splits": len(g)}
        for col in ("val_ap", "test_ap", "test_roc_auc", "test_p_at_50"):
            if col in g and g[col].notna().any():
                m, s = summarise(g[col].dropna())
                row[f"{col}_mean"], row[f"{col}_sd"] = m, s
        for col in ("fit_seconds", "score_seconds", "tune_seconds", "n_configs"):
            if col in g and g[col].notna().any():
                row[col] = float(g[col].mean())
        out.append(row)
    return pd.DataFrame(out)


def format_pm(mean, sd, digits=3) -> str:
    if pd.isna(mean):
        return "--"
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def pretty_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Human-readable version of the summary table, ranked by test AP."""
    rows = []
    for _, r in summary.iterrows():
        rows.append({
            "Model": r["label"],
            "Val AP": format_pm(r.get("val_ap_mean"), r.get("val_ap_sd")),
            "Test AP": format_pm(r.get("test_ap_mean"), r.get("test_ap_sd")),
            "Test ROC-AUC": format_pm(r.get("test_roc_auc_mean"), r.get("test_roc_auc_sd")),
            "Test P@50": format_pm(r.get("test_p_at_50_mean"), r.get("test_p_at_50_sd")),
            "#configs": "--" if pd.isna(r.get("n_configs")) else int(r["n_configs"]),
            "fit (ms)": "--" if pd.isna(r.get("fit_seconds")) else f"{1e3 * r['fit_seconds']:.3g}",
            "score (ms)": "--" if pd.isna(r.get("score_seconds")) else f"{1e3 * r['score_seconds']:.3g}",
            "_sort": r.get("test_ap_mean", -1) if not pd.isna(r.get("test_ap_mean", np.nan)) else -1,
        })
    df = pd.DataFrame(rows).sort_values("_sort", ascending=False).drop(columns="_sort")
    return df.reset_index(drop=True)


def to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def to_latex(summary: pd.DataFrame, caption: str, label: str) -> str:
    """booktabs table for the IEEEtran report (test AP, val AP, ROC-AUC)."""
    s = summary.copy()
    s["_sort"] = s.get("test_ap_mean", pd.Series([-1] * len(s))).fillna(-1)
    s = s.sort_values("_sort", ascending=False)
    esc = lambda t: t.replace("_", r"\_").replace("&", r"\&")  # noqa: E731
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{tabular}{lccc}", r"\toprule",
             r"Model & Val AP & Test AP & Test ROC-AUC \\", r"\midrule"]
    for _, r in s.iterrows():
        f = lambda m, d: "--" if pd.isna(r.get(m)) else rf"${r[m]:.3f}\pm{r[d]:.3f}$"  # noqa: E731
        lines.append(f"{esc(r['label'])} & {f('val_ap_mean', 'val_ap_sd')} & "
                     f"{f('test_ap_mean', 'test_ap_sd')} & {f('test_roc_auc_mean', 'test_roc_auc_sd')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def pairwise_table(splits: list[Split], pairs: list[tuple[str, str]],
                   scores_dir: Path = SCORES_DIR) -> pd.DataFrame:
    """Paired bootstrap on each test set: AP(a) - AP(b), 95% CI, and wins across splits."""
    rows = []
    for a, b in pairs:
        diffs, cis = [], []
        for s in splits:
            if not (score_path(a, s.index, scores_dir).exists() and score_path(b, s.index, scores_dir).exists()):
                continue
            da, db = load_scores(a, s.index, scores_dir), load_scores(b, s.index, scores_dir)
            if "test_scores" not in da or "test_scores" not in db:
                continue
            r = paired_bootstrap_diff(s.y_test, mean_score(da["test_scores"]), mean_score(db["test_scores"]))
            diffs.append(r["delta_ap"])
            cis.append(f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]")
        if diffs:
            rows.append({
                "A vs B": f"{label_of(a)}  -  {label_of(b)}",
                "ΔAP per split": ", ".join(f"{d:+.3f}" for d in diffs),
                "95% CI per split": " ".join(cis),
                "mean ΔAP": f"{np.mean(diffs):+.3f}",
                "A wins": f"{sum(d > 0 for d in diffs)}/{len(diffs)}",
            })
    return pd.DataFrame(rows)


def falsifier_verdict(per_split: pd.DataFrame, quantum="quantum_ocsvm",
                      baselines=("rbf_ocsvm", "iforest")) -> pd.DataFrame:
    """Operational version of the synopsis falsifier.

    The quantum model must beat the mean test AP of the better baseline by more than
    one pooled SD across splits.  Advantage is only claimed if it beats EVERY listed
    baseline.  Pass baselines=(..., 'autoencoder') for the stricter check.
    """
    def col(model):
        g = per_split[(per_split.model == model) & per_split.get("test_ap", pd.Series(dtype=float)).notna()]
        return g.sort_values("split")["test_ap"].to_numpy()

    q = col(quantum)
    if len(q) == 0:
        return pd.DataFrame()
    rows = []
    for b in baselines:
        c = col(b)
        if len(c) == 0:
            continue
        sd_pool = np.sqrt((q.std(ddof=SD_DDOF) ** 2 + c.std(ddof=SD_DDOF) ** 2) / 2) if len(q) > 1 else 0.0
        margin = q.mean() - c.mean()
        rows.append({"baseline": label_of(b), "quantum mean": q.mean(), "baseline mean": c.mean(),
                     "margin": margin, "1 pooled SD": sd_pool,
                     "advantage established": bool(margin > sd_pool)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def _style():
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "axes.grid": True,
                         "grid.alpha": 0.25, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 9})


def plot_pr_curves(splits: list[Split], model_keys: list[str], scores_dir: Path = SCORES_DIR,
                   which: str = "test", save: Path | None = None, title: str | None = None):
    """Fraud-positive PR curves, one panel per split, with the prevalence floor."""
    _style()
    fig, axes = plt.subplots(1, len(splits), figsize=(4.2 * len(splits), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, splits):
        y = s.y_test if which == "test" else s.y_val
        for k in model_keys:
            if not score_path(k, s.index, scores_dir).exists():
                continue
            d = load_scores(k, s.index, scores_dir)
            if f"{which}_scores" not in d:
                continue
            sc = mean_score(d[f"{which}_scores"])
            p, r = pr_curve(y, sc)
            ax.plot(r, p, color=MODEL_COLORS.get(k), lw=1.6,
                    label=f"{label_of(k)} (AP {average_precision(y, sc):.2f})")
        ax.axhline(y.mean(), ls="--", color="k", lw=0.9, label=f"prevalence {y.mean():.3f}")
        ax.set(xlabel="Recall (fraud)", title=f"Split {s.index} - {which}", xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(fontsize=6.5, loc="lower left")
    axes[0].set_ylabel("Precision (fraud)")
    if title:
        fig.suptitle(title, y=1.02)
    fig.tight_layout()
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, bbox_inches="tight")
    return fig


def plot_ap_summary(per_split: pd.DataFrame, summary: pd.DataFrame, save: Path | None = None,
                    metric: str = "test_ap", title: str | None = None):
    """Per-split dots, mean +/- SD bars, prevalence line."""
    _style()
    order = (summary.sort_values(f"{metric}_mean", ascending=True)["model"].tolist())
    fig, ax = plt.subplots(figsize=(6.4, 0.45 * len(order) + 1.6))
    markers = ["o", "s", "^", "D", "v"]
    for yi, key in enumerate(order):
        g = per_split[per_split.model == key].sort_values("split")
        m, sd = summarise(g[metric])
        ax.errorbar(m, yi, xerr=sd, fmt="none", ecolor="k", capsize=3, lw=1.2, zorder=2)
        ax.plot(m, yi, "|", color="k", ms=14, mew=2, zorder=3)
        for (_, r), mk in zip(g.iterrows(), markers):
            ax.plot(r[metric], yi, mk, color=MODEL_COLORS.get(key, "C0"), ms=5.5, alpha=.9, zorder=4)
    prev = per_split["test_prevalence"].mean() if "test_prevalence" in per_split else 0.091
    ax.axvline(prev, ls="--", color="k", lw=0.9)
    ax.text(prev + 0.01, 0.35 if len(order) > 1 else 0, f"prevalence {prev:.3f}", fontsize=7, va="bottom")
    n_sp = per_split["split"].nunique()
    handles = [plt.Line2D([], [], marker=markers[i], ls="", color="0.4", label=f"split {i}") for i in range(n_sp)]
    handles.append(plt.Line2D([], [], marker="|", ls="", color="k", ms=10, mew=2, label="mean ± SD"))
    ax.legend(handles=handles, fontsize=7, loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=n_sp + 1, frameon=False)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([label_of(k) for k in order])
    ax.set(xlabel=("Test" if metric == "test_ap" else "Validation") + " average precision (fraud)",
           xlim=(0, 1))
    if title:
        ax.set_title(title, fontsize=9, y=1.12)
    fig.tight_layout()
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, bbox_inches="tight")
    return fig


def plot_val_vs_test(per_split: pd.DataFrame, save: Path | None = None):
    """Validation AP of the selected config vs test AP, one point per (model, split).

    Marker shape = split. Points on both sides of the diagonal mean the split's difficulty, not
    only selection optimism, drives the gap.
    """
    _style()
    d = per_split.dropna(subset=["test_ap"])
    d = d[d.model != "random"]
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    markers = ["o", "s", "^", "D", "v"]
    for key, g in d.groupby("model"):
        for _, r in g.iterrows():
            ax.scatter(r["val_ap"], r["test_ap"], color=MODEL_COLORS.get(key), s=34,
                       marker=markers[int(r["split"]) % len(markers)])
    ax.plot([0.5, 1], [0.5, 1], "k--", lw=0.8)
    h = [plt.Line2D([], [], marker="o", ls="", color=MODEL_COLORS.get(k), label=label_of(k)) for k in d.model.unique()]
    h += [plt.Line2D([], [], marker=markers[i], ls="", color="0.4", label=f"split {i}") for i in range(d["split"].nunique())]
    ax.set(xlabel="Validation AP (selected config)", ylabel="Test AP", xlim=(0.6, 1), ylim=(0.6, 1),
           title="Validation vs test AP (diagonal: equal)")
    ax.legend(handles=h, fontsize=6.5, loc="lower right")
    fig.tight_layout()
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, bbox_inches="tight")
    return fig


def plot_tuning(model_keys: list[str], splits: list[Split], tuning_dir: Path = TUNING_DIR,
                save: Path | None = None):
    """Validation AP of every config tried, sorted: how sensitive is each model to its settings?"""
    _style()
    ncol = min(4, len(model_keys))
    nrow = int(np.ceil(len(model_keys) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.9 * nrow), sharey=True, squeeze=False)
    flat = axes.ravel()
    for ax in flat[len(model_keys):]:
        ax.axis("off")
    for ax, key in zip(flat, model_keys):
        for s in splits:
            p = Path(tuning_dir) / f"{key}__split{s.index}.csv"
            if not p.exists():
                continue
            t = pd.read_csv(p).sort_values("val_ap_mean", ascending=False)
            ax.plot(range(len(t)), t["val_ap_mean"], lw=1.4, label=f"split {s.index}")
        ax.axhline(splits[0].prevalence_val, ls="--", color="k", lw=0.8)
        ax.set(title=label_of(key), xlabel="config rank (best to worst)")
        ax.legend(fontsize=6.5)
    for r in range(nrow):
        axes[r, 0].set_ylabel("Validation AP")
    fig.tight_layout()
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, bbox_inches="tight")
    return fig
