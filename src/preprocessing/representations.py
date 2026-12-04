"""Fresh, serializable supervised pipelines with fold-fitted PCA or LDA."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin, clone, is_classifier, is_regressor
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.features.policy import get_features
from src.preprocessing.builders import build_preprocessor
from src.tuning.protocol import require_supervised


class InputSchemaGuard(TransformerMixin, BaseEstimator):
    """Reject extra IDs/outcomes and missing columns before learned processing."""

    def __init__(self, features, task=None):
        self.features = features
        self.task = task

    def _validate(self, X):
        if not isinstance(X, pd.DataFrame) or X.columns.duplicated().any():
            raise ValueError("Pipeline inputs must be a DataFrame with unique named columns.")
        if set(X.columns) != set(self.features):
            raise ValueError("Pipeline inputs must contain exactly the active policy features; no IDs/outcomes.")
        return X.loc[:, list(self.features)]

    def fit(self, X, y=None):
        X = self._validate(X)
        if self.task == "classification" and (y is None or set(np.asarray(y)) != {0, 1}):
            raise ValueError("Classification pipelines require both binary training classes 0 and 1.")
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(self.features, dtype=object)
        return self

    def transform(self, X):
        check_is_fitted(self)
        return self._validate(X)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        return self.feature_names_in_.copy()


class BoundedDensifier(TransformerMixin, BaseEstimator):
    """Bound a float64 dense matrix allocation, not the whole process memory."""

    def __init__(self, max_dense_bytes=256 * 1024 * 1024):
        self.max_dense_bytes = max_dense_bytes

    def _check(self, X):
        if isinstance(self.max_dense_bytes, bool) or not isinstance(self.max_dense_bytes, int) or self.max_dense_bytes < 1:
            raise ValueError("max_dense_bytes must be a positive integer.")
        if len(X.shape) != 2:
            raise ValueError("Representation input must be two-dimensional.")
        required = int(X.shape[0]) * int(X.shape[1]) * np.dtype(float).itemsize
        if required > self.max_dense_bytes:
            raise MemoryError(f"Dense matrix needs {required} bytes; budget is {self.max_dense_bytes}.")

    def fit(self, X, y=None):
        self._check(X)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self)
        self._check(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Representation width changed after fitting.")
        result = X.astype(float).toarray() if sparse.issparse(X) else np.asarray(X, dtype=float)
        if not np.isfinite(result).all():
            raise ValueError("Prepared inputs must be finite before dimensionality reduction.")
        return result

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        return np.asarray(input_features if input_features is not None else
                          [f"x{i}" for i in range(self.n_features_in_)], dtype=object)


def prepare_estimator(task, estimator, seed):
    """Keep model fitting reproducible and reject hidden, non-group-aware holdouts."""
    require_supervised(task)
    model = clone(estimator)
    if not (is_classifier(model) if task == "classification" else is_regressor(model)):
        raise ValueError("Estimator type does not match the supervised task.")
    params = model.get_params(deep=True)
    if type(model).__name__ in {"GradientBoostingRegressor", "GradientBoostingClassifier"} and params.get("n_iter_no_change") is not None:
        raise ValueError("Disable GradientBoosting's internal early-stopping holdout.")
    updates = {}
    for key, value in params.items():
        leaf = key.split("__")[-1]
        if leaf == "cv":
            raise ValueError("Use an external shared search, not an estimator with internal CV.")
        if (leaf == "early_stopping" and value is not False) or (leaf == "early_stopping_rounds" and value is not None):
            raise ValueError("Disable internal early stopping; its holdout is not group-aware.")
        if leaf == "probability" and value:
            raise ValueError("SVC probability calibration uses internal CV; use decision_function or reviewed group calibration.")
        if leaf == "random_state":
            if value not in (None, seed):
                raise ValueError("Estimator random_state must match the protocol seed.")
            updates[key] = seed
        if leaf == "n_jobs":
            if value not in (None, 1):
                raise ValueError("Use one estimator worker for the common memory/timing protocol.")
    return model.set_params(**updates)


def build_model_pipeline(task, config, estimator, *, model_family="linear",
                         representation="original", pca_components=0.95,
                         max_dense_bytes=256 * 1024 * 1024, require_dense=False, seed=42):
    """Return an unfitted pipeline; owners compare these on identical task folds.

    For an isolated representation comparison use the same model_family and
    preprocessing before original/PCA/LDA. Tree estimators can use scaled
    inputs for that comparison without changing the M1 tree baseline.
    """
    require_supervised(task)
    if representation not in {"original", "pca", "lda"}:
        raise ValueError("representation must be original, pca, or lda.")
    if representation == "lda" and task != "classification":
        raise ValueError("LDA representation is classification-only.")
    if representation == "pca":
        if isinstance(pca_components, bool) or not (
            isinstance(pca_components, int) and pca_components >= 1 or
            isinstance(pca_components, float) and 0 < pca_components < 1
        ):
            raise ValueError("PCA components must be a positive integer or variance fraction between 0 and 1.")
        reducer = PCA(n_components=pca_components, svd_solver="full", random_state=seed)
    elif representation == "lda":
        reducer = LinearDiscriminantAnalysis(n_components=1, solver="svd")
    else:
        reducer = "passthrough"
    return Pipeline([
        ("schema", InputSchemaGuard(tuple(get_features(task, config)), task=task)),
        ("preprocess", build_preprocessor(task, config, model_family=model_family)),
        ("dense", BoundedDensifier(max_dense_bytes) if representation != "original" or require_dense else "passthrough"),
        ("reduce", reducer),
        ("model", prepare_estimator(task, estimator, seed)),
    ])


def representation_summary(pipeline, representation):
    """Summarize the fitted full-training refit; fold widths may differ."""
    check_is_fitted(pipeline.named_steps["preprocess"])
    result = {"representation": representation,
              "prepared_features": len(pipeline.named_steps["preprocess"].get_feature_names_out())}
    reducer = pipeline.named_steps["reduce"]
    if representation == "pca":
        result.update(components=int(reducer.n_components_),
                      explained_variance_ratio=reducer.explained_variance_ratio_.tolist(),
                      cumulative_explained_variance=float(reducer.explained_variance_ratio_.sum()))
    elif representation == "lda":
        result.update(components=int(reducer.scalings_.shape[1]),
                      explained_discriminant_ratio=reducer.explained_variance_ratio_.tolist())
    return result
