"""PCA reconstruction detector from Quantum-OC-SVM's classical baselines."""

from sklearn.decomposition import PCA


def fit(X_train, n_components):
    return PCA(n_components=n_components, svd_solver="full").fit(X_train)


def score(model, X):
    return ((model.inverse_transform(model.transform(X)) - X) ** 2).sum(axis=1)
