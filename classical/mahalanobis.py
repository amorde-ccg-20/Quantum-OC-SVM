"""Shrinkage Mahalanobis detector and grid from Quantum-OC-SVM's classical baseline."""

import numpy as np
from sklearn.covariance import LedoitWolf


SHRINKAGE_GRID = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, "ledoit_wolf")


def fit(X_train, shrinkage):
    mean = X_train.mean(axis=0)
    if shrinkage == "ledoit_wolf":
        precision = LedoitWolf().fit(X_train).precision_
    else:
        covariance = np.cov(X_train, rowvar=False)
        n_features = covariance.shape[0]
        target = shrinkage * np.trace(covariance) / n_features * np.eye(n_features)
        precision = np.linalg.inv((1 - shrinkage) * covariance + target)
    return {"mean": mean, "precision": precision}


def score(model, X):
    """Squared distance from the legitimate-training mean. Higher means more anomalous."""
    centered = X - model["mean"]
    return np.einsum("ij,jk,ik->i", centered, model["precision"], centered)
