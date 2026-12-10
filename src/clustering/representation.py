"""Clustering-only schema guard and explicitly bounded sensitivity representation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from src.data.booking_input import BookingInputError, _validate_value


class ClusteringSchema(TransformerMixin, BaseEstimator):
    def __init__(self, features):
        self.features = features

    def _check(self, X):
        if not isinstance(X, pd.DataFrame) or not X.columns.is_unique:
            raise ValueError("Provide a DataFrame with unique feature columns.")
        if set(X.columns) != set(self.features):
            raise ValueError("Clustering requires exactly the saved feature columns; remove outcomes and IDs.")
        return X.loc[:, list(self.features)]

    def fit(self, X, y=None):
        self._check(X)
        self.n_features_in_ = len(self.features)
        return self

    def transform(self, X):
        check_is_fitted(self, "n_features_in_")
        return self._check(X)


class BoundedNumeric(TransformerMixin, BaseEstimator):
    """Clip specified standardized numeric outputs; leave one-hot columns intact.

    The limit is a declared sensitivity setting, not learned from test data.
    This changes distances and is never applied to the raw CSV or M1 pipeline.
    """
    def __init__(self, indices=(), limit=3.0):
        self.indices = indices
        self.limit = limit

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        if values.ndim != 2 or not np.isfinite(values).all():
            raise ValueError("Expected a finite two-dimensional representation.")
        if not np.isfinite(self.limit) or self.limit <= 0:
            raise ValueError("Numeric bound must be finite and positive.")
        if any(i < 0 or i >= values.shape[1] for i in self.indices):
            raise ValueError("Numeric output index outside representation.")
        self.n_features_in_ = values.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "n_features_in_")
        values = np.array(X, dtype=float, copy=True)
        if values.ndim != 2 or values.shape[1] != self.n_features_in_ or not np.isfinite(values).all():
            raise ValueError("Representation shape or finite-value check failed.")
        values[:, self.indices] = np.clip(values[:, self.indices], -self.limit, self.limit)
        return values


def validate_clustering_bookings(frame, features):
    """Reuse Zeina's field semantics; her public dispatcher supports supervised tasks only."""
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique or set(frame) != set(features):
        raise ValueError("Input CSV must contain exactly the saved clustering features.")
    if frame.empty:
        raise ValueError("Provide at least one booking.")
    records = []
    for position, row in enumerate(frame.to_dict(orient="records")):
        values, errors = {}, {}
        for field in features:
            value = row[field]
            if pd.isna(value):
                value = None
            try:
                values[field] = _validate_value(field, value)
            except ValueError as exc:
                errors[field] = str(exc)
        if errors:
            raise BookingInputError({f"row {position}: {field}": error for field, error in errors.items()})
        records.append(values)
    return pd.DataFrame(records, columns=list(features))
