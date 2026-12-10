"""Behavior checks for M2 distance sensitivity, selection and saved inference."""
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline

import main
from src.clustering import complete
from src.clustering.complete import assess, predict, ranked, run
from src.clustering.representation import BoundedNumeric, ClusteringSchema, validate_clustering_bookings
from src.features.policy import get_features
from src.preprocessing.builders import build_preprocessor
from src.settings import load_config


def bookings():
    return pd.DataFrame({
        "LeadTime": [10, 200, 12, 220, 7, 190], "ArrivalDateMonth": ["July"]*6,
        "Adults": [1, 2, 1, 2, 1, 2], "Children": [0, 1, 0, 1, 0, 1],
        "Babies": [0]*6, "Meal": ["BB"]*6, "MarketSegment": ["Direct"]*6,
        "DistributionChannel": ["Direct"]*6, "IsRepeatedGuest": [0]*6,
        "ReservedRoomType": ["A"]*6, "CustomerType": ["Transient"]*6,
    })


def test_bound_changes_only_declared_numeric_columns_without_mutation():
    values = np.array([[100., 0., 1.], [-8., 1., 0.]])
    original = values.copy()
    transformer = BoundedNumeric(indices=(0,), limit=3)
    result = transformer.fit_transform(values)
    np.testing.assert_array_equal(result, [[3, 0, 1], [-3, 1, 0]])
    np.testing.assert_array_equal(values, original)
    assert clone(transformer).get_params() == transformer.get_params()
    with pytest.raises(ValueError):
        transformer.transform(np.ones((2, 4)))


@pytest.mark.parametrize("limit", [0, -1, float("nan"), float("inf")])
def test_bound_rejects_invalid_limit(limit):
    with pytest.raises(ValueError):
        BoundedNumeric(indices=(0,), limit=limit).fit(np.ones((3, 2)))


def test_schema_reorders_and_rejects_outcomes_and_ids():
    X = bookings()
    schema = ClusteringSchema(tuple(X.columns)).fit(X)
    pd.testing.assert_frame_equal(schema.transform(X[X.columns[::-1]]), X)
    for extra in ["IsCanceled", "ADR", "row_id"]:
        with pytest.raises(ValueError):
            schema.transform(X.assign(**{extra: 0}))
    with pytest.raises(ValueError):
        schema.transform(X.drop(columns="Children"))


def test_input_validation_reuses_shared_semantics():
    X = bookings().astype(object)
    X.loc[0, "Children"] = None
    X.loc[0, "Meal"] = "UNSEEN"
    cleaned = validate_clustering_bookings(X, list(X))
    assert pd.isna(cleaned.loc[0, "Children"])
    assert cleaned.loc[0, "Meal"] == "UNSEEN"
    for field, value in [("Adults", 1.5), ("Babies", -1), ("IsRepeatedGuest", 2), ("ArrivalDateMonth", "Invalid")]:
        invalid = X.copy()
        invalid.loc[0, field] = value
        with pytest.raises(ValueError):
            validate_clustering_bookings(invalid, list(X))


def test_eligibility_rejects_singleton_even_with_separated_geometry():
    Z = np.r_[np.zeros((99, 2)), [[100, 100]]]
    record, _ = assess(Z, np.r_[np.zeros(99, dtype=int), 1], 2, True, 42)
    assert record["maximum_share"] == 0.99
    assert not record["eligible"]


def test_ranking_uses_silhouette_then_db_then_fewer_clusters():
    def item(s, db, k):
        return {"metrics": {"silhouette": s, "davies_bouldin": db}, "n_clusters": k, "parameters": {}}
    candidates = [item(.2, .1, 2), item(.3, 2, 2), item(.3, 1, 4), item(.3, 1, 3)]
    assert ranked(candidates) == [candidates[3], candidates[2], candidates[1], candidates[0]]


def test_saved_predict_does_not_fit_and_preserves_existing_output(tmp_path, monkeypatch):
    config = load_config(main.PROJECT_ROOT / "config.yaml")
    X = bookings()[get_features("clustering", config)]
    pipeline = Pipeline([("schema", ClusteringSchema(tuple(X))),
                         ("preprocess", build_preprocessor("clustering", config)),
                         ("model", KMeans(n_clusters=2, n_init=2, random_state=42))]).fit(X)
    artifact = tmp_path / "saved"
    artifact.mkdir()
    path = artifact / "assignment_pipeline.joblib"
    joblib.dump(pipeline, path)
    metadata = {"features": list(X), "algorithm": "kmeans", "representation": "shared",
                "pipeline_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (artifact / "metadata.json").write_text(json.dumps(metadata))
    query = X.iloc[:2].copy()
    query.loc[0, "Meal"] = "UNSEEN"
    input_path, output_path = tmp_path/"input.csv", tmp_path/"output.csv"
    query.to_csv(input_path, index=False)
    def no_fit(*args, **kwargs):
        raise AssertionError("Inference must not fit a model.")
    monkeypatch.setattr(KMeans, "fit", no_fit)
    predict(input_path, output_path, artifact)
    result = pd.read_csv(output_path)
    np.testing.assert_array_equal(result.cluster, pipeline.predict(query))
    with pytest.raises(FileExistsError):
        predict(input_path, output_path, artifact)
    path.write_bytes(path.read_bytes()+b"changed")
    with pytest.raises(ValueError, match="checksum"):
        predict(input_path, tmp_path/"second.csv", artifact)


def test_run_refuses_to_overwrite_existing_evidence(tmp_path):
    output = tmp_path/"evidence"
    output.mkdir()
    with pytest.raises(FileExistsError):
        run({}, tmp_path, output, tmp_path/"artifacts")


def test_cluster_parser_exposes_run_view_and_predict():
    parser = main.build_parser()
    assert parser.parse_args(["cluster", "run"]).cluster_action == "run"
    assert parser.parse_args(["cluster", "view"]).cluster_action == "view"
    args = parser.parse_args(["cluster", "predict", "--input", "a.csv", "--output", "b.csv"])
    assert args.input == "a.csv" and args.output == "b.csv"


@pytest.mark.parametrize("outcome", ["IsCanceled", "ADR", "ReservationStatus", "ReservationStatusDate"])
def test_m2_runner_requests_train_and_rejects_outcome_columns(tmp_path, monkeypatch, outcome):
    config = load_config(main.PROJECT_ROOT/"config.yaml")
    X = pd.concat([bookings()]*20, ignore_index=True).assign(**{outcome: 0})
    calls = []
    def load(task, root, subset, *, config):
        calls.append((task, root, subset, config))
        return X, None
    monkeypatch.setattr(complete, "get_task_data", load)
    with pytest.raises(ValueError, match="outcomes"):
        run(config, tmp_path, tmp_path/"results", tmp_path/"artifacts")
    assert calls == [("clustering", tmp_path, "train", config)]
    assert not (tmp_path/"results").exists()


def test_m2_runner_rejects_supplied_target(tmp_path, monkeypatch):
    config = load_config(main.PROJECT_ROOT/"config.yaml")
    X = pd.concat([bookings()]*20, ignore_index=True)
    monkeypatch.setattr(complete, "get_task_data", lambda *args, **kwargs: (X, pd.Series([0]*len(X))))
    with pytest.raises(ValueError, match="outcomes"):
        run(config, tmp_path, tmp_path/"results", tmp_path/"artifacts")


def test_m2_preprocessing_receives_only_training_ids_and_custom_config(tmp_path, monkeypatch):
    config = load_config(main.PROJECT_ROOT/"config.yaml")
    config["preprocessing"]["skewed_numeric_features"] = []
    X = pd.concat([bookings()]*20, ignore_index=True)
    X.index = np.arange(1000, 1000+len(X))
    (tmp_path/"data").mkdir()
    X.to_csv(tmp_path/"data/H2.csv", index=False)
    requested, fitted = [], []
    class StopAtFit(RuntimeError):
        pass
    def load(task, root, subset, *, config):
        requested.append((task, subset, config))
        return X, None
    class Probe:
        def fit_transform(self, frame):
            fitted.append(frame.index.tolist())
            raise StopAtFit("observed preprocessing fit")
    def builder(task, supplied_config, *, model_family):
        assert task == "clustering" and model_family == "distance"
        assert supplied_config is config
        assert supplied_config["preprocessing"]["skewed_numeric_features"] == []
        return Probe()
    monkeypatch.setattr(complete, "get_task_data", load)
    monkeypatch.setattr(complete, "build_preprocessor", builder)
    with pytest.raises(StopAtFit):
        run(config, tmp_path, tmp_path/"results", tmp_path/"artifacts")
    assert requested == [("clustering", "train", config)]
    assert fitted == [X.index.tolist()]


def test_m2_cli_propagates_custom_config_and_paths(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import yaml
    config = load_config(main.PROJECT_ROOT/"config.yaml")
    config["preprocessing"]["skewed_numeric_features"] = []
    path = tmp_path/"custom config.yaml"
    path.write_text(yaml.safe_dump(config))
    calls = []
    def runner(supplied, root, output, artifacts):
        calls.append((supplied, root, output, artifacts))
    monkeypatch.setattr(main, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(main, "import_module", lambda name: SimpleNamespace(run=runner) if name=="src.clustering.complete" else pytest.fail(name))
    monkeypatch.setattr("sys.argv", ["main.py", "--config", str(path), "cluster", "run", "--output", "results", "--artifacts", "saved"])
    assert main.main() == 0
    assert calls == [(config, tmp_path, tmp_path/"results", tmp_path/"saved")]


def test_source_verification_accepts_git_line_endings():
    from src.clustering.verify_complete import source_checksum_matches
    lf = b"x = 1\ny = 2\n"
    crlf = lf.replace(b"\n", b"\r\n")
    assert source_checksum_matches(lf, hashlib.sha256(crlf).hexdigest())
    assert source_checksum_matches(crlf, hashlib.sha256(lf).hexdigest())


def test_source_verification_rejects_changed_code():
    from src.clustering.verify_complete import source_checksum_matches
    original = b"x = 1\n"
    assert not source_checksum_matches(b"x = 2\r\n", hashlib.sha256(original).hexdigest())
