import joblib
import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from src.data.booking_input import validate_booking_input
from src.preprocessing.representations import build_model_pipeline
from src.regression.milestone2 import ROOT, candidates, predict_booking
from src.settings import load_config


def test_regression_pairs_and_controlled_pca():
    runs = list(candidates())
    assert len(runs) == 7
    for baseline, tuned in zip(runs[:6:2], runs[1:6:2]):
        assert type(baseline[1]) is type(tuned[1])
        assert baseline[4] == {}
        assert all(len(set(values)) >= 2 for values in tuned[4].values())
    assert runs[0][1].get_params() == runs[-1][1].get_params()
    assert runs[0][2:6] == runs[-1][2:6]
    assert runs[-1][-1] == "pca"


def test_booking_prediction_round_trip(tmp_path):
    config = load_config(ROOT / "config.yaml")
    from src.features.policy import get_features
    from src.data.schema import INTEGER_COLUMNS
    booking = {key: 1 if key in INTEGER_COLUMNS else "A"
               for key in get_features("regression", config)}
    booking.update(ArrivalDateMonth="July", ArrivalDateYear=2016)
    X = validate_booking_input("regression", booking, config=config)
    pipeline = build_model_pipeline("regression", config, LinearRegression())
    pipeline.fit(X, [92.5])
    path = tmp_path / "model.joblib"
    joblib.dump(pipeline, path)
    restored = joblib.load(path)
    assert predict_booking(restored, dict(reversed(list(booking.items()))), config) == pytest.approx(92.5)
    np.testing.assert_array_equal(restored.predict(X), pipeline.predict(X))
    with pytest.raises(ValueError):
        predict_booking(restored, dict(booking, ADR=92.5), config)


def test_modified_artifact_rejected_before_loading(tmp_path):
    from src.regression.milestone2 import load_regression
    (tmp_path / "freeze.json").write_text('{"artifact_sha256":"different"}')
    (tmp_path / "regression.joblib").write_bytes(b"modified")
    with pytest.raises(ValueError, match="frozen"):
        load_regression(tmp_path)


def test_final_result_cannot_be_overwritten(tmp_path):
    from src.regression.milestone2 import final
    evidence = tmp_path / "final_test.json"
    evidence.write_text("original")
    with pytest.raises(FileExistsError):
        final(tmp_path, tmp_path, {})
    assert evidence.read_text() == "original"
