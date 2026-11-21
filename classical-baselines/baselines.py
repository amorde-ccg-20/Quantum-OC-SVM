"""
baselines.py -- classical anomaly-detection baselines for the quantum OC-SVM project.

Every model is trained on the 200 LEGITIMATE training transactions of a
split only, scored on that split's validation and test partitions, and compared
with the shared metrics in ``evaluation.py``.

PROTOCOL (identical for every model, so the comparison is fair)
----------------------------------------------------------------
* Tuning sees ONLY the validation partition (550 rows, 50 frauds).
  The test partition is not touched until the configuration has been chosen.
* A configuration is chosen per split by highest validation AP (ties -> first in grid order).
  Stochastic models (Isolation Forest, autoencoder, random scorer) are run with
  SEEDS = 0..4; a config's validation AP is the mean over seeds.
* The chosen config is refit and scored on validation + test.  Reported test AP is the
  mean over seeds of the per-seed AP (no ensembling advantage over deterministic models).
* Every model gets a comparable tuning budget (see ``budget_table``).

Run everything:   python baselines.py            (cached)    |   python baselines.py --force
"""
from __future__ import annotations

import argparse
import itertools
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np
import pandas as pd
import torch
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM
from torch import nn

import evaluation as ev

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

SEEDS = (0, 1, 2, 3, 4)


# --------------------------------------------------------------------------- #
# Model implementations.  Signature: (params, seed, X_train, [X_eval, ...])
#   -> (list of fraud-score arrays, fit_seconds, score_seconds)         HIGH = FRAUD
# --------------------------------------------------------------------------- #
def _iforest(params, seed, Xtr, evals):
    t0 = perf_counter()
    m = IsolationForest(**params, random_state=seed, n_jobs=1).fit(Xtr)
    t1 = perf_counter()
    out = [-m.score_samples(X) for X in evals]
    return out, t1 - t0, perf_counter() - t1


class _AE(nn.Module):
    """Symmetric autoencoder. 'shallow': d->k->d (tanh bottleneck); 'deep': d->h->k->h->d."""

    def __init__(self, d, k, hidden):
        super().__init__()
        if hidden == 0:
            self.enc = nn.Sequential(nn.Linear(d, k), nn.Tanh())
            self.dec = nn.Linear(k, d)
        else:
            self.enc = nn.Sequential(nn.Linear(d, hidden), nn.ELU(), nn.Linear(hidden, k))
            self.dec = nn.Sequential(nn.Linear(k, hidden), nn.ELU(), nn.Linear(hidden, d))

    def forward(self, x):
        return self.dec(self.enc(x))


def _autoencoder(params, seed, Xtr, evals):
    t0 = perf_counter()
    torch.manual_seed(seed)
    X = torch.as_tensor(Xtr, dtype=torch.float32)
    net = _AE(X.shape[1], params["bottleneck"], params["hidden"])
    opt = torch.optim.Adam(net.parameters(), lr=5e-3, weight_decay=params["weight_decay"])
    loss_fn = nn.MSELoss()
    for _ in range(params["epochs"]):          # full batch: 200 rows
        opt.zero_grad()
        loss_fn(net(X), X).backward()
        opt.step()
    t1 = perf_counter()
    net.eval()
    out = []
    with torch.no_grad():
        for Xe in evals:                        # score = per-transaction reconstruction MSE
            Xe = torch.as_tensor(Xe, dtype=torch.float32)
            out.append(((net(Xe) - Xe) ** 2).mean(dim=1).numpy().astype(float))
    return out, t1 - t0, perf_counter() - t1


def _pca_recon(params, seed, Xtr, evals):
    t0 = perf_counter()
    m = PCA(n_components=params["n_components"], svd_solver="full").fit(Xtr)
    t1 = perf_counter()
    out = [((m.inverse_transform(m.transform(X)) - X) ** 2).sum(axis=1) for X in evals]
    return out, t1 - t0, perf_counter() - t1


def _mahalanobis(params, seed, Xtr, evals):
    t0 = perf_counter()
    mu = Xtr.mean(axis=0)
    if params["shrinkage"] == "ledoit_wolf":
        prec = LedoitWolf().fit(Xtr).precision_
    else:
        C, s = np.cov(Xtr, rowvar=False), params["shrinkage"]
        prec = np.linalg.inv((1 - s) * C + s * np.trace(C) / C.shape[0] * np.eye(C.shape[0]))
    t1 = perf_counter()
    out = [np.einsum("ij,jk,ik->i", X - mu, prec, X - mu) for X in evals]
    return out, t1 - t0, perf_counter() - t1


def _knn(params, seed, Xtr, evals):
    t0 = perf_counter()
    nn_ = NearestNeighbors(n_neighbors=params["k"]).fit(Xtr)
    t1 = perf_counter()
    out = []
    for X in evals:
        dist = nn_.kneighbors(X)[0]
        out.append(dist.mean(axis=1) if params["agg"] == "mean" else dist[:, -1])
    return out, t1 - t0, perf_counter() - t1


def _lof(params, seed, Xtr, evals):
    t0 = perf_counter()
    m = LocalOutlierFactor(n_neighbors=params["n_neighbors"], metric=params["metric"],
                           novelty=True).fit(Xtr)
    t1 = perf_counter()
    out = [-m.score_samples(X) for X in evals]
    return out, t1 - t0, perf_counter() - t1


def _rbf_ocsvm(params, seed, Xtr, evals):
    t0 = perf_counter()
    m = OneClassSVM(kernel="rbf", gamma=params["gamma"], nu=params["nu"]).fit(Xtr)
    t1 = perf_counter()
    out = [ev.to_fraud_score(m.decision_function(X)) for X in evals]
    return out, t1 - t0, perf_counter() - t1


def _random(params, seed, Xtr, evals):
    rng = np.random.default_rng(seed)
    return [rng.random(len(X)) for X in evals], 0.0, 0.0


@dataclass
class ModelSpec:
    key: str
    family: str
    description: str
    axes: dict
    fit_score: Callable
    stochastic: bool = False
    grid: list = field(init=False)

    def __post_init__(self):
        names = list(self.axes)
        self.grid = [dict(zip(names, vals)) for vals in itertools.product(*self.axes.values())]

    @property
    def seeds(self):
        return SEEDS if self.stochastic else (0,)


SPECS: dict[str, ModelSpec] = {s.key: s for s in [
    ModelSpec("iforest", "tree ensemble (required)",
              "Random axis-parallel partitions; anomalies are isolated in fewer splits. "
              "Fraud score = -sklearn score_samples.",
              {"n_estimators": [100, 300, 1000], "max_samples": [8, 16, 32, 64, 128, 200],
               "max_features": [0.1, 0.25, 0.5, 0.75, 1.0]}, _iforest, stochastic=True),
    ModelSpec("autoencoder", "neural network (required)",
              "Fully connected autoencoder trained on legitimate transactions (Adam, full batch, MSE). "
              "Fraud score = per-transaction reconstruction error. hidden=0: 30-k-30 (tanh); "
              "hidden=64: 30-64-k-64-30 (ELU).",
              {"bottleneck": [2, 4, 8, 16, 24], "hidden": [0, 64], "weight_decay": [0.0, 1e-3],
               "epochs": [300, 1000, 3000, 10000]}, _autoencoder, stochastic=True),
    ModelSpec("pca_recon", "linear reconstruction (extra)",
              "Project onto top-k principal components of normal data; score = squared reconstruction error. "
              "The linear counterpart of the autoencoder.",
              {"n_components": [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 26, 28, 29]}, _pca_recon),
    ModelSpec("mahalanobis", "Gaussian density (extra)",
              "Squared Mahalanobis distance to the normal-data mean; covariance shrunk towards a scaled identity "
              "(200 samples, 30 features).",
              {"shrinkage": [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, "ledoit_wolf"]}, _mahalanobis),
    ModelSpec("knn", "distance-based (extra)",
              "Distance to the k nearest normal training transactions (mean of k, or k-th). "
              "A kernel-free analogue of 'similarity to normal data'.",
              {"k": [1, 2, 3, 5, 8, 12, 20, 35, 50, 100], "agg": ["mean", "kth"]}, _knn),
    ModelSpec("lof", "local density (extra)",
              "Local Outlier Factor in novelty mode (fit on normal data, score new points).",
              {"n_neighbors": [2, 3, 5, 10, 20, 35, 50, 75, 100, 150],
               "metric": ["euclidean", "manhattan"]}, _lof),
    ModelSpec("rbf_ocsvm_ref", "kernel OC-SVM (reference)",
              "Re-run of the RBF one-class SVM baseline (rbf-baseline/, standard preprocessing, per-split "
              "selection) under this exact protocol, with a coarser 55-config grid, so it is scored by the "
              "same code as every other model. "
              "Fraud score = -decision_function.",
              {"gamma": [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0],
               "nu": [0.01, 0.05, 0.1, 0.2, 0.5]}, _rbf_ocsvm),
    ModelSpec("random", "floor",
              "Uniform random scores. Expected AP = prevalence (0.091), the floor every model must clear.",
              {"dummy": [0]}, _random, stochastic=True),
]}
REQUIRED = ["iforest", "autoencoder"]
EXTRAS = ["pca_recon", "mahalanobis", "knn", "lof"]


# --------------------------------------------------------------------------- #
# Tuning (validation only) and final scoring
# --------------------------------------------------------------------------- #
def _pkey(params: dict) -> str:
    return json.dumps(params, sort_keys=True)


def tune(spec: ModelSpec, split: ev.Split) -> pd.DataFrame:
    """Score every config on the VALIDATION partition. Test data is not an argument."""
    rows = []
    for params in spec.grid:
        aps = [ev.average_precision(split.y_val, spec.fit_score(params, sd, split.X_train, [split.X_val])[0][0])
               for sd in spec.seeds]
        rows.append({"params": _pkey(params), "val_ap_mean": float(np.mean(aps)),
                     "val_ap_sd": float(np.std(aps, ddof=1)) if len(aps) > 1 else 0.0,
                     "val_ap_per_seed": json.dumps([round(a, 6) for a in aps])})
    return pd.DataFrame(rows)


def final_scores(spec: ModelSpec, split: ev.Split, params: dict):
    """Refit the chosen config for every seed; score validation and test."""
    val, test, fit_s, score_s = [], [], [], []
    for sd in spec.seeds:
        (v, t), f, s = spec.fit_score(params, sd, split.X_train, [split.X_val, split.X_test])
        val.append(v), test.append(t), fit_s.append(f), score_s.append(s)
    val, test = np.array(val), np.array(test)
    if not spec.stochastic:
        val, test = val[0], test[0]
    return val, test, float(np.mean(fit_s)), float(np.mean(score_s))


def run_model(key: str, splits: list[ev.Split], force: bool = False, verbose: bool = True) -> dict:
    spec = SPECS[key]
    ev.TUNING_DIR.mkdir(parents=True, exist_ok=True)
    ev.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    cfg_path = ev.CONFIG_DIR / f"{key}.json"
    done = all(ev.score_path(key, s.index).exists() and (ev.TUNING_DIR / f"{key}__split{s.index}.csv").exists()
               for s in splits)
    if done and cfg_path.exists() and not force:
        if verbose:
            print(f"[{key}] cached")
        return json.loads(cfg_path.read_text())

    record = {"model": key, "label": ev.label_of(key), "family": spec.family,
              "description": spec.description, "grid_axes": spec.axes, "n_configs": len(spec.grid),
              "seeds": list(spec.seeds), "selection_rule": "highest mean validation AP, ties -> first in grid",
              "splits": {}}
    for s in splits:
        t0 = perf_counter()
        table = tune(spec, s)
        tune_s = perf_counter() - t0
        table.to_csv(ev.TUNING_DIR / f"{key}__split{s.index}.csv", index=False)
        best = table.loc[table["val_ap_mean"].idxmax()]   # idxmax returns the first max
        params = json.loads(best["params"])
        val, test, fit_s, score_s = final_scores(spec, s, params)
        ev.save_scores(key, s.index, val, test, val_row_id=s.row_id_val, test_row_id=s.row_id_test,
                       fit_seconds=fit_s, score_seconds=score_s, tune_seconds=tune_s,
                       n_configs=len(spec.grid), config=params)
        record["splits"][str(s.index)] = {"params": params, "val_ap": float(best["val_ap_mean"]),
                                          "tune_seconds": tune_s, "fit_seconds": fit_s,
                                          "score_seconds": score_s}
        if verbose:
            tm = ev.seed_mean_metrics(s.y_test, test)
            print(f"[{key}] split {s.index}: val AP {best['val_ap_mean']:.3f} | test AP {tm['ap']:.3f} "
                  f"| {params} | tune {tune_s:.0f}s")
    cfg_path.write_text(json.dumps(record, indent=2, default=str))
    return record


def run_all(models=None, force: bool = False, verbose: bool = True) -> dict:
    splits = ev.load_all_splits()
    ev.check_splits(splits)
    return {k: run_model(k, splits, force, verbose) for k in (models or list(SPECS))}


# --------------------------------------------------------------------------- #
# Robustness: one global config per model instead of per-split selection
# --------------------------------------------------------------------------- #
def global_config_analysis(splits: list[ev.Split], models=None) -> pd.DataFrame:
    """Pick the config with best MEAN validation AP over the 3 splits, report test AP with it.

    Per-split selection with only 50 validation frauds is noisy; if the two protocols disagree
    a lot, the model is fragile. This is a robustness check, not a replacement for the main table.
    """
    rows = []
    for key in models or list(SPECS):
        spec = SPECS[key]
        tabs = [pd.read_csv(ev.TUNING_DIR / f"{key}__split{s.index}.csv").set_index("params") for s in splits]
        mean_val = sum(t["val_ap_mean"] for t in tabs) / len(tabs)
        best_key = mean_val.idxmax()
        params = json.loads(best_key)
        test_aps = []
        for s in splits:
            _, test, _, _ = final_scores(spec, s, params)
            test_aps.append(ev.seed_mean_metrics(s.y_test, test)["ap"])
        m, sd = ev.summarise(test_aps)
        rows.append({"model": key, "label": ev.label_of(key), "global config": best_key,
                     "mean val AP (3 splits)": float(mean_val[best_key]),
                     "test AP per split": ", ".join(f"{a:.3f}" for a in test_aps),
                     "test AP mean": m, "test AP sd": sd})
    return pd.DataFrame(rows)


def budget_table() -> pd.DataFrame:
    """How much search each model got (lecture check #1: comparable tuning budget)."""
    rows = []
    for k, s in SPECS.items():
        rows.append({"Model": ev.label_of(k), "Family": s.family, "# configs": len(s.grid),
                     "# seeds": len(s.seeds), "# fits per split": len(s.grid) * len(s.seeds),
                     "Searched axes": ", ".join(f"{a} ({len(v)})" for a, v in s.axes.items())})
    return pd.DataFrame(rows)


def edge_report(models=None) -> pd.DataFrame:
    """Flag chosen values that sit on the edge of a numeric search axis.

    A winner on the edge means the grid was probably too narrow (the true optimum may lie outside).
    Axes with <= 2 values and non-numeric values are ignored.
    """
    rows = []
    for key in models or list(SPECS):
        spec = SPECS[key]
        cfg = json.loads((ev.CONFIG_DIR / f"{key}.json").read_text())
        for split, rec in cfg["splits"].items():
            for axis, values in spec.axes.items():
                nums = [v for v in values if isinstance(v, (int, float))]
                chosen = rec["params"][axis]
                if len(nums) > 2 and isinstance(chosen, (int, float)) and chosen in (min(nums), max(nums)):
                    rows.append({"model": ev.label_of(key), "split": int(split), "axis": axis, "chosen": chosen,
                                 "edge": "lower" if chosen == min(nums) else "upper"})
    return pd.DataFrame(rows, columns=["model", "split", "axis", "chosen", "edge"])


def feature_signal_table(splits: list[ev.Split]) -> pd.DataFrame:
    """Single-feature fraud signal: AP when the score is |z| (distance from the normal mean).

    A diagnostic, not a model.  Also answers 'does Time leak the label?' (it does not) and ranks
    features for any later qubit-count reduction.  Ranked by VALIDATION AP; test AP shown to confirm.
    """
    rows = []
    for j, name in enumerate(splits[0].feature_names):
        v = [ev.average_precision(s.y_val, np.abs(s.X_val[:, j])) for s in splits]
        t = [ev.average_precision(s.y_test, np.abs(s.X_test[:, j])) for s in splits]
        rows.append({"feature": name, "val AP |z|": np.mean(v), "test AP |z|": np.mean(t)})
    return pd.DataFrame(rows).sort_values("val AP |z|", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Report: tables + figures written to results/
# --------------------------------------------------------------------------- #
def build_report(splits=None, scores_dir=ev.SCORES_DIR) -> dict:
    splits = splits or ev.load_all_splits()
    ev.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    ev.FIG_DIR.mkdir(parents=True, exist_ok=True)
    per_split = ev.per_split_table(splits, scores_dir=scores_dir)
    summary = ev.summary_table(per_split)
    pretty = ev.pretty_summary(summary)

    per_split.to_csv(ev.TABLES_DIR / "per_split_results.csv", index=False)
    summary.to_csv(ev.TABLES_DIR / "summary_results.csv", index=False)
    (ev.TABLES_DIR / "summary_results.md").write_text(ev.to_markdown(pretty) + "\n")
    (ev.TABLES_DIR / "summary_results.tex").write_text(ev.to_latex(
        summary, "Average precision (fraud positive) on held-out test data, mean $\\pm$ SD over three splits.",
        "tab:results") + "\n")

    present = [k for k in summary["model"] if k != "random"]
    main_curves = [k for k in ["iforest", "autoencoder", "rbf_ocsvm_ref", "rbf_ocsvm", "quantum_ocsvm"] if k in present]
    ev.plot_pr_curves(splits, main_curves, scores_dir, "test", ev.FIG_DIR / "pr_curves_test.png",
                      "Fraud-positive precision-recall curves (test)")
    ev.plot_pr_curves(splits, main_curves, scores_dir, "val", ev.FIG_DIR / "pr_curves_val.png",
                      "Fraud-positive precision-recall curves (validation)")
    ev.plot_pr_curves(splits, present, scores_dir, "test", ev.FIG_DIR / "pr_curves_test_all_models.png",
                      "All models (test)")
    ev.plot_ap_summary(per_split, summary, ev.FIG_DIR / "ap_summary_test.png", "test_ap",
                       "Test AP: per split (markers), mean ± SD over 3 splits (bar)")
    ev.plot_ap_summary(per_split, summary, ev.FIG_DIR / "ap_summary_val.png", "val_ap",
                       "Validation AP: per split (markers), mean ± SD (bar)")
    ev.plot_val_vs_test(per_split, ev.FIG_DIR / "val_vs_test.png")
    ev.plot_tuning([k for k in present if k in SPECS], splits, ev.TUNING_DIR, ev.FIG_DIR / "tuning_sensitivity.png")
    return {"per_split": per_split, "summary": summary, "pretty": pretty}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="ignore cache and re-tune")
    ap.add_argument("--models", nargs="*", default=None, choices=list(SPECS))
    args = ap.parse_args()
    t0 = perf_counter()
    run_all(args.models, args.force)
    out = build_report()
    print("\n" + ev.to_markdown(out["pretty"]))
    print(f"\nglobal-config robustness check:\n{global_config_analysis(ev.load_all_splits()).to_string()}")
    print(f"\ndone in {perf_counter() - t0:.0f}s  ->  {ev.RESULTS_DIR}")
