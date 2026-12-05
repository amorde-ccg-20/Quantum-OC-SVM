"""Report precision@50 for the archived PCA selections using saved test scores."""

import argparse
import csv
from pathlib import Path

import numpy as np


FEATURE_SETS = {"q90": "Q90", "c30-plus-q90": "CQ120"}
FIELDS = ("representation", "split", "k", "frauds_in_top_50", "test_precision_at_50")


def precision_row(archive, result, representation, k, prefix=""):
    path = archive / result[f"{prefix}test_scores"]
    with np.load(path, allow_pickle=False) as data:
        labels, scores = data["labels"], data["scores"]
    if (labels.ndim != 1 or len(labels) < 50 or scores.shape != labels.shape
            or not np.isin(labels, (0, 1)).all() or not np.isfinite(scores).all()):
        raise ValueError(f"Invalid held-out labels or scores in {path}")
    top = np.argsort(-scores, kind="stable")[:50]
    frauds = int(labels[top].sum())
    precision = frauds / 50
    if not np.isclose(precision, float(result[f"{prefix}test_p_at_50"]), rtol=0, atol=1e-12):
        raise ValueError(f"Saved precision@50 differs from the scores in {path}")
    return {"representation": representation, "split": result["split"], "k": int(k),
            "frauds_in_top_50": frauds, "test_precision_at_50": f"{precision:.2f}"}


def write_report(archive, output):
    with (archive / "results.csv").open(newline="", encoding="utf-8") as file:
        results = list(csv.DictReader(file))
    classical = [precision_row(archive, row, "C30", row["fixed_n_components"], "baseline_")
                 for row in results if row["representation"] == "q90"]
    selected = [precision_row(archive, row, FEATURE_SETS[row["representation"]], row["n_components"])
                for row in results]
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows([*classical, *selected])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_report(args.archive, args.output)
    print(args.output)
