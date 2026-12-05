import json

import numpy as np
import pytest
from scipy.stats import randint
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

from src.tuning.folds import make_group_folds
from src.tuning.search import json_value, run_search


@pytest.mark.parametrize("task,representation", [("regression", "original"), ("regression", "pca"),
                                                 ("classification", "original"), ("classification", "pca"),
                                                 ("classification", "lda")])
def test_search_fit_boundaries_and_evidence(task, representation, m2_data, m2_config, tmp_path, monkeypatch):
    d = m2_data(task)
    model = LinearRegression() if task == "regression" else LogisticRegression(max_iter=1000)
    space = {"model__fit_intercept": [True, False]} if task == "regression" else {"model__C": [.1, 1.]}
    fitted_ids = []
    original = ColumnTransformer.fit_transform
    def capture(transformer, X, y=None, **kwargs):
        fitted_ids.append(tuple(X.index))
        return original(transformer, X, y=y, **kwargs)
    monkeypatch.setattr(ColumnTransformer, "fit_transform", capture)
    outcome = run_search(d, model, space, config=m2_config, project_root=tmp_path,
                         representation=representation, output_path="results/run.json")
    allowed = [tuple(d.X.iloc[train].index) for train, _ in make_group_folds(task, d.X, d.y, d.groups, config=m2_config)]
    assert len(fitted_ids) == 2 * len(allowed) + 1
    assert all(ids in allowed for ids in fitted_ids[:-1])
    assert fitted_ids[-1] == tuple(d.X.index)
    record = outcome.record
    assert record["test_set_evaluated"] is False and record["validation_set_evaluated"] is False
    assert record["stage"] == "tuned" and record["candidate_count"] == 2
    assert record["cv_fit_count"] == 6
    assert len(record["trials"]) == 2
    assert all(len(trial["fold_scores"]) == 3 for trial in record["trials"])
    assert record["train_seconds"] >= 0 and record["search_seconds"] >= record["train_seconds"]
    assert json.loads((tmp_path / "results/run.json").read_text()) == record
    assert np.isfinite(outcome.pipeline.predict(d.X)).all()
    if task == "regression": assert record["metrics"]["cv_mae"] == -record["metrics"]["primary_cv_score"]
    else: assert record["classification_decision"]["positive_class"] == 1


def test_random_candidate_sampling_is_seeded_and_recorded(m2_data, m2_config, tmp_path):
    d = m2_data()
    kwargs = dict(config=m2_config, project_root=tmp_path, search_type="random", n_iter=3)
    a = run_search(d, LogisticRegression(max_iter=1000), {"model__C": [.01, .1, 1., 10.]}, **kwargs)
    b = run_search(d, LogisticRegression(max_iter=1000), {"model__C": [.01, .1, 1., 10.]}, **kwargs)
    assert [t["parameters"] for t in a.record["trials"]] == [t["parameters"] for t in b.record["trials"]]
    assert [t["fold_scores"] for t in a.record["trials"]] == [t["fold_scores"] for t in b.record["trials"]]
    assert a.record["fold_fingerprint"] == b.record["fold_fingerprint"]
    assert json_value(randint(2, 8))["distribution"] == "randint"


def test_one_fixed_configuration_is_baseline_not_tuning(m2_data, m2_config, tmp_path):
    d = m2_data("regression")
    outcome = run_search(d, LinearRegression(), {}, config=m2_config, project_root=tmp_path, stage="baseline")
    assert outcome.record["stage"] == "baseline" and outcome.record["candidate_count"] == 1
    with pytest.raises(ValueError, match="at least two"):
        run_search(d, LinearRegression(), {}, config=m2_config, project_root=tmp_path)


@pytest.mark.parametrize("space", [{"schema": ["passthrough", "drop"]},
                                   {"model__random_state": [None, 42]},
                                   {"model__n_jobs": [1, 2]},
                                   {"model__early_stopping": [False, True]}])
def test_cannot_bypass_shared_processing_or_internal_split_guards(space, m2_data, m2_config, tmp_path):
    d = m2_data("regression")
    model = HistGradientBoostingRegressor(early_stopping=False)
    with pytest.raises(ValueError):
        run_search(d, model, space, config=m2_config, project_root=tmp_path)


def test_budget_and_existing_evidence_rejected_before_fit(m2_data, m2_config, tmp_path, monkeypatch):
    d = m2_data()
    def no_fit(*args, **kwargs): raise AssertionError("Must fail before fitting")
    monkeypatch.setattr(LogisticRegression, "fit", no_fit)
    with pytest.raises(ValueError, match="budget"):
        run_search(d, LogisticRegression(), {"model__C": [1., 2., 3.]}, config=m2_config, project_root=tmp_path, max_candidates=2)
    path = tmp_path / "existing.json"
    path.write_text("preserve this")
    with pytest.raises(FileExistsError):
        run_search(d, LogisticRegression(), {"model__C": [1., 2.]}, config=m2_config, project_root=tmp_path, output_path=path)
    assert path.read_text() == "preserve this"


def test_nontraining_context_is_rejected(m2_data, m2_config, tmp_path):
    d = m2_data()
    d.context["evaluation_pool"] = "test"
    with pytest.raises(ValueError, match="training pool"):
        run_search(d, LogisticRegression(), {"model__C": [1., 2.]}, config=m2_config, project_root=tmp_path)
