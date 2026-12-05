import copy

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression, LogisticRegression, LogisticRegressionCV
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted

from src.data.booking_input import validate_booking_input
from src.preprocessing.representations import BoundedDensifier, build_model_pipeline, representation_summary


@pytest.mark.parametrize("task,representation", [("regression", "original"), ("regression", "pca"),
                                                 ("classification", "original"), ("classification", "pca"),
                                                 ("classification", "lda")])
def test_fresh_serializable_pipeline_and_transform_reuse(task, representation, m2_data, m2_config, tmp_path):
    d = m2_data(task)
    model = LinearRegression() if task == "regression" else LogisticRegression(max_iter=1000)
    first = build_model_pipeline(task, m2_config, model, representation=representation)
    second = build_model_pipeline(task, m2_config, model, representation=representation)
    with pytest.raises(NotFittedError):
        check_is_fitted(first.named_steps["preprocess"])
    assert first.named_steps["preprocess"] is not second.named_steps["preprocess"]
    first.fit(d.X.iloc[:80], d.y.iloc[:80])
    before = first.named_steps["preprocess"].named_transformers_["numeric"].named_steps["impute"].statistics_.copy()
    probe = d.X.iloc[[-1]].copy()
    probe["Children"] = np.nan
    probe["Meal"] = "__HELD_OUT_ONLY__"
    probe["LeadTime"] = 9999
    expected = first.predict(probe)
    assert np.isfinite(expected).all()
    np.testing.assert_array_equal(before, first.named_steps["preprocess"].named_transformers_["numeric"].named_steps["impute"].statistics_)
    encoder = first.named_steps["preprocess"].named_transformers_["categorical"].named_steps["encode"]
    assert all("__HELD_OUT_ONLY__" not in levels for levels in encoder.categories_)
    path = tmp_path / "pipeline.joblib"
    joblib.dump(first, path)
    reloaded = joblib.load(path)
    np.testing.assert_allclose(expected, reloaded.predict(probe))
    np.testing.assert_allclose(expected, reloaded.predict(probe[probe.columns[::-1]]))
    if task == "classification":
        np.testing.assert_allclose(first.predict_proba(probe), reloaded.predict_proba(probe))
        assert reloaded.classes_.tolist() == [0, 1]
    summary = representation_summary(first, representation)
    if representation == "pca": assert summary["cumulative_explained_variance"] >= .95
    if representation == "lda": assert summary["components"] == 1
    with pytest.raises(NotFittedError):
        check_is_fitted(second.named_steps["preprocess"])
    assert not hasattr(model, "n_features_in_")


@pytest.mark.parametrize("representation", ["pca", "lda"])
def test_reducer_learns_only_the_training_representation(representation, m2_data, m2_config):
    d = m2_data()
    X, y = d.X.iloc[:72], d.y.iloc[:72]
    pipeline = build_model_pipeline("classification", m2_config, LogisticRegression(max_iter=1000), representation=representation)
    pipeline.fit(X, y)
    prepared = pipeline.named_steps["preprocess"].transform(X)
    if sparse.issparse(prepared): prepared = prepared.toarray()
    reducer = pipeline.named_steps["reduce"]
    if representation == "pca":
        np.testing.assert_allclose(reducer.mean_, prepared.mean(axis=0))
    else:
        for pos, label in enumerate(reducer.classes_):
            np.testing.assert_allclose(reducer.means_[pos], prepared[y.to_numpy() == label].mean(axis=0))
    learned = copy.deepcopy(reducer.__dict__)
    held_out = d.X.iloc[72:].copy()
    held_out["LeadTime"] = 99999
    pipeline.predict(held_out)
    for key, value in learned.items():
        if isinstance(value, np.ndarray): np.testing.assert_array_equal(value, reducer.__dict__[key])


@pytest.mark.parametrize("extra", ["row_id", "group_id", "IsCanceled", "ADR", "ReservationStatus"])
def test_schema_rejects_metadata_and_outcomes(extra, m2_data, m2_config):
    d = m2_data()
    pipeline = build_model_pipeline("classification", m2_config, LogisticRegression())
    with pytest.raises(ValueError, match="policy"):
        pipeline.fit(d.X.assign(**{extra: 1}), d.y)
    with pytest.raises(NotFittedError):
        check_is_fitted(pipeline.named_steps["preprocess"])


def test_dense_budget_fails_before_allocation(monkeypatch):
    matrix = sparse.csr_matrix((10, 100))
    def forbidden(*args, **kwargs):
        raise AssertionError("Dense allocation happened before budget validation")
    monkeypatch.setattr(sparse.csr_matrix, "toarray", forbidden)
    with pytest.raises(MemoryError, match="budget"):
        BoundedDensifier(max_dense_bytes=100).fit_transform(matrix)


def test_dense_output_checks_transform_size_and_values():
    dense = BoundedDensifier(max_dense_bytes=64).fit(np.zeros((2, 2)))
    with pytest.raises(MemoryError): dense.transform(np.zeros((10, 2)))
    with pytest.raises(ValueError, match="width"): dense.transform(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="finite"): dense.transform(np.array([[np.nan, 1]]))


@pytest.mark.parametrize("components", [True, 0, -1, 1.0, 1.2, "95%"])
def test_invalid_pca_components_fail_at_construction(components, m2_config):
    with pytest.raises(ValueError, match="components"):
        build_model_pipeline("regression", m2_config, LinearRegression(), representation="pca", pca_components=components)


@pytest.mark.parametrize("model", [HistGradientBoostingRegressor(), GradientBoostingRegressor(n_iter_no_change=5), RandomForestRegressor(n_jobs=-1),
                                   RandomForestRegressor(random_state=99)])
def test_unsafe_internal_holdouts_and_worker_seed_changes_fail(model, m2_config):
    with pytest.raises(ValueError): build_model_pipeline("regression", m2_config, model)


@pytest.mark.parametrize("model", [SVC(probability=True), LogisticRegressionCV()])
def test_hidden_classification_cv_is_rejected(model, m2_config):
    with pytest.raises(ValueError, match="CV"):
        build_model_pipeline("classification", m2_config, model)


def test_lda_is_classification_only_and_estimator_must_match(m2_config):
    with pytest.raises(ValueError, match="classification-only"):
        build_model_pipeline("regression", m2_config, LinearRegression(), representation="lda")
    with pytest.raises(ValueError, match="type"):
        build_model_pipeline("classification", m2_config, LinearRegression())


def test_direct_classification_fit_rejects_nonbinary_labels(m2_data, m2_config):
    d = m2_data()
    d.y.iloc[0] = 2
    pipeline = build_model_pipeline("classification", m2_config, LogisticRegression(), representation="lda")
    with pytest.raises(ValueError, match="binary"):
        pipeline.fit(d.X, d.y)
