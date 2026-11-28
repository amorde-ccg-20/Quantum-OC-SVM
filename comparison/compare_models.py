"""
compare_models.py -- classical, RBF and quantum OC-SVMs scored by one code path.

The classical baselines (``classical-baselines/``), the RBF baseline (``rbf-baseline/``)
and the quantum experiments (``results/test/``) store their per-transaction scores in
different layouts. This script brings them into the shared score format of
``classical-baselines/evaluation.py`` and produces the comparison tables and figures in
``comparison/results/``.

What it does
------------
1. Loads the three fixed splits in ``data/`` and runs the integrity checks.
2. Copies the classical score files and converts the RBF and quantum test-score files.
   For every converted file it verifies that the transaction ids and labels equal the
   shared split (re-ordering rows by transaction id if needed) and that the recomputed
   average precision equals the value stored by the run that produced it.
3. Cross-checks the harness re-run of the RBF OC-SVM against the RBF baseline.
4. Writes the summary and per-split tables, paired bootstrap differences and the
   falsifier verdict, plus the PR-curve and AP-summary figures.

Run from anywhere:  ``python comparison/compare_models.py``
Only the standard scientific stack is needed (numpy, pandas, scikit-learn, matplotlib).
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "classical-baselines"))
import evaluation as ev  # noqa: E402

OUT = HERE / "results"
SCORES = OUT / "scores"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"

CLASSICAL_SCORES = REPO / "classical-baselines" / "results" / "scores"
RBF_DIR = REPO / "rbf-baseline" / "artifacts"
RBF_STORED = RBF_DIR / "strong" / "final_models_per_split.csv"

# Classical keys in classical-baselines/results/scores that are not copied: the RBF OC-SVM
# is represented by the three variants from rbf-baseline/ (the re-run is cross-checked).
SKIP_CLASSICAL = {"rbf_ocsvm_ref"}

# key -> (directory with scores/<split>-test.npz and the stored per-split APs, description)
# quantum: <dir>/summary.json   rbf: rbf-baseline/artifacts/strong/final_models_per_split.csv
QUANTUM = {
    "q0": ("results/test/q0-map/q0-baseline-test", "RY angle encoding, no entanglement"),
    "rzz": ("results/test/rzz-map/rzz-best-test", "RY angle encoding + linear RZZ entanglement"),
    "iqp": ("results/test/iqp-map/iqp-best-test", "IQP-inspired map (H, RZ, linear RZZ, 2 repetitions)"),
    "iqp_trainable": ("results/test/iqp-map/iqp-learning/s6-best-test-cpu",
                      "Trainable projected IQP map (independent per-repetition weights, S6)"),
    "pauli": ("results/test/pauli-map/pauli-best-test", "Pauli [Z, XX] map, linear entanglement"),
    "realamp": ("results/test/real-amp-map/real-amp-best-noiseless-test",
                "RealAmplitudes map (linear entanglement)"),
    "pauli_noisy": ("results/noisy-sim/pauli-noisy-sim",
                    "Pauli [Z, XX] map under depolarizing noise (frozen models, test only)"),
}
RBF = {
    "rbf_paper": ("rbf-paper", "standard scaling, configuration selected per split"),
    "rbf_shared": ("rbf-shared", "standard scaling, one configuration shared by all splits"),
    "rbf_tuned": ("rbf-tuned", "quantile transform, Time dropped, one shared configuration"),
}
QUANTUM_MODELS = ["q0", "rzz", "iqp", "iqp_trainable", "realamp", "pauli"]  # noiseless, frozen models
SYNOPSIS_BASELINES = ("rbf_paper", "iforest")            # the synopsis falsifier baselines
ALL_BASELINES = ("rbf_paper", "rbf_shared", "rbf_tuned", "iforest", "autoencoder", "mahalanobis")


def _import_one(key, split, src_npz, stored_ap, desc, source):
    """Validate one external score file against the shared split and save it."""
    d = np.load(src_npz)
    ids, labels, scores = d["ids"], d["labels"], d["scores"].astype(float)
    if not np.array_equal(ids, split.row_id_test):
        if set(ids) != set(split.row_id_test) or len(ids) != len(split.row_id_test):
            raise ValueError(f"{key} split {split.index}: transaction ids differ from the shared split")
        order = pd.Series(np.arange(len(ids)), index=ids).loc[split.row_id_test].to_numpy()
        ids, labels, scores = ids[order], labels[order], scores[order]
    if not np.array_equal(labels, split.y_test):
        raise ValueError(f"{key} split {split.index}: labels differ from the shared split")
    ap = ev.average_precision(split.y_test, scores)
    if abs(ap - stored_ap) > 1e-9:
        raise ValueError(f"{key} split {split.index}: recomputed AP {ap:.6f} != stored {stored_ap:.6f}")
    if ap <= ev.average_precision(split.y_test, -scores):
        raise ValueError(f"{key} split {split.index}: score direction is reversed (high must be fraud)")
    ev.save_scores(key, split.index, test_scores=scores, test_row_id=split.row_id_test,
                   config={"source": source, "description": desc}, scores_dir=SCORES)


def import_external_scores(splits) -> None:
    """Convert quantum and RBF test scores to the shared format."""
    for key, (rel, desc) in QUANTUM.items():
        src = REPO / rel
        stored = {s["split"]: s["test_ap"] for s in json.loads((src / "summary.json").read_text())["splits"]}
        for sp in splits:
            _import_one(key, sp, src / "scores" / f"{sp.index}-test.npz", stored[f"split_{sp.index}"], desc, rel)
    stored_rbf = pd.read_csv(RBF_STORED).set_index(["model", "split"])["test_ap"]
    for key, (name, desc) in RBF.items():
        for sp in splits:
            _import_one(key, sp, RBF_DIR / "scores" / name / f"{sp.index}-test.npz",
                        float(stored_rbf[(name, sp.index)]), desc, f"rbf-baseline/artifacts/scores/{name}")


def check_rbf_rerun(per_split: pd.DataFrame, tol: float = 1e-3) -> str:
    """The harness re-run of the RBF OC-SVM must match the dedicated RBF baseline."""
    rerun = ev.per_split_table(ev.load_all_splits(), ["rbf_ocsvm_ref"], CLASSICAL_SCORES)
    a = rerun.set_index("split")["test_ap"]
    b = per_split[per_split.model == "rbf_paper"].set_index("split")["test_ap"]
    diff = (a - b.reindex(a.index)).abs().max()
    if diff > tol:
        raise ValueError(f"RBF re-run differs from rbf-baseline/ by {diff:.4f} (> {tol})")
    return f"RBF OC-SVM re-run vs rbf-baseline/ (standard, per-split): max |test AP difference| = {diff:.1e}"


def main() -> None:
    splits = ev.load_all_splits()
    ev.check_splits(splits)

    if SCORES.exists():
        shutil.rmtree(SCORES)
    SCORES.mkdir(parents=True)
    for p in sorted(CLASSICAL_SCORES.glob("*.npz")):
        if p.name.split("__")[0] not in SKIP_CLASSICAL:
            shutil.copy2(p, SCORES / p.name)
    import_external_scores(splits)
    for d in (TABLES, FIGURES):
        d.mkdir(parents=True, exist_ok=True)

    ps = ev.per_split_table(splits, scores_dir=SCORES)
    print(check_rbf_rerun(ps))
    summary = ev.summary_table(ps)
    pretty = ev.pretty_summary(summary)

    ps.to_csv(TABLES / "per_split_results.csv", index=False)
    summary.to_csv(TABLES / "summary_results.csv", index=False)
    # Validation AP is not defined for the converted rows (their score files hold test scores only).
    pretty = pretty.drop(columns=["Val AP", "#configs", "fit (ms)", "score (ms)"])
    (TABLES / "summary_results.md").write_text(ev.to_markdown(pretty) + "\n")
    print("\nTest results, mean ± SD over 3 splits (ranked by test AP)\n")
    print(ev.to_markdown(pretty))

    # Paired bootstrap on every split: same resamples for both models.
    pairs = [("q0", b) for b in ("rbf_paper", "rbf_tuned", "iforest", "autoencoder", "mahalanobis")]
    pairs += [("rzz", "q0"), ("iqp", "q0"), ("iqp_trainable", "iqp"),
              ("iqp_trainable", "realamp"), ("iqp_trainable", "q0"),
              ("pauli", "q0"), ("pauli_noisy", "pauli")]
    pw = ev.pairwise_table(splits, pairs, scores_dir=SCORES)
    pw.to_csv(TABLES / "pairwise_bootstrap.csv", index=False)
    print("\nPaired bootstrap (ΔAP = A - B, 95% CI per split)\n")
    print(pw.to_string(index=False))

    # Falsifier: a quantum model must beat a baseline's mean test AP by more than one pooled SD,
    # and is credited with an advantage only if it does so against EVERY baseline in the set.
    detail, verdicts = [], []
    synopsis_labels = {ev.label_of(b) for b in SYNOPSIS_BASELINES}
    for q in QUANTUM_MODELS:
        v = ev.falsifier_verdict(ps, q, ALL_BASELINES)
        v.insert(0, "quantum model", ev.label_of(q))
        v["in synopsis check"] = v["baseline"].isin(synopsis_labels)
        detail.append(v)
        adv = v["advantage established"]
        verdicts.append({"quantum model": ev.label_of(q),
                         "beats synopsis baselines (RBF, Isolation Forest)": bool(adv[v["in synopsis check"]].all()),
                         "beats all six baselines": bool(adv.all())})
    detail = pd.concat(detail, ignore_index=True)
    verdicts = pd.DataFrame(verdicts)
    detail.to_csv(TABLES / "falsifier_detail.csv", index=False)
    verdicts.to_csv(TABLES / "falsifier_verdict.csv", index=False)
    print("\nFalsifier check: a model establishes an advantage over a baseline when its mean test AP "
          "exceeds the baseline's by more than one pooled SD across splits.\n")
    print(detail.round(3).to_string(index=False))
    print("\nVerdict (the advantage must hold against EVERY baseline in the set)\n")
    print(verdicts.to_string(index=False))

    # Figures
    curves = ["q0", "rzz", "iqp", "iqp_trainable", "realamp", "pauli",
              "mahalanobis", "autoencoder", "rbf_tuned", "iforest"]
    ev.plot_pr_curves(splits, curves, SCORES, "test", FIGURES / "pr_curves_test.png",
                      "Fraud-positive precision-recall curves (test)")
    ev.plot_ap_summary(ps, summary, FIGURES / "ap_summary_test.png", "test_ap",
                       "Test average precision, mean ± SD over 3 splits")
    print(f"\nWrote tables to {TABLES.relative_to(REPO)} and figures to {FIGURES.relative_to(REPO)}")


if __name__ == "__main__":
    main()
