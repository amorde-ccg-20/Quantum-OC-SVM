"""Metrics shared by the prevalence reports."""

import numpy as np


def precision_at_k(y, scores, k):
    top = np.argsort(-scores, kind="stable")[:k]
    return float(y[top].mean())


def summarise(values):
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0
