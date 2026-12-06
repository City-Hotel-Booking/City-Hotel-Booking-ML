import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import ParameterGrid
from src.classification.milestone2 import candidates, metrics_for, probabilities, threshold_choice, THRESHOLDS


def test_declared_experiments():
    rows = list(candidates())
    assert len(rows) == 8
    assert len({r[0] for r in rows}) == 8
    assert {r[6] for r in rows} == {'original', 'pca', 'lda'}
    for name, model, family, dense, space, stage, rep in rows:
        assert len(ParameterGrid(space)) >= (2 if stage == 'tuned' else 1)
        assert model.get_params().get('early_stopping', False) is False


def test_threshold_choice_improves_f1():
    y = pd.Series([0, 0, 1, 1])
    scores = np.array([.1, .2, .35, .45])
    best, trials = threshold_choice(y, scores)
    assert len(trials) == len(THRESHOLDS)
    assert best['metrics']['f1'] == 1
    assert best['metrics']['f1'] >= metrics_for(y, scores, .5)['metrics']['f1']


def test_probability_class_order():
    class Reversed:
        classes_ = np.array([1, 0])
        def predict_proba(self, X):
            return np.array([[.8, .2], [.1, .9]])
    np.testing.assert_array_equal(probabilities(Reversed(), None), [.8, .1])


def test_final_requires_approval_before_any_data_access(tmp_path, monkeypatch):
    from src.classification import milestone2 as m
    def forbidden(*args, **kwargs):
        pytest.fail('Test data accessed before approval')
    monkeypatch.setattr(m, 'get_task_data', forbidden)
    with pytest.raises(ValueError, match='approval'):
        m.final(tmp_path, tmp_path, {})


def test_final_result_cannot_be_overwritten(tmp_path):
    from src.classification.milestone2 import final
    result = tmp_path / 'final_test.json'
    result.write_text('original')
    with pytest.raises(FileExistsError):
        final(tmp_path, tmp_path, {}, approved=True)
    assert result.read_text() == 'original'


def test_artifact_tampering_rejected_before_deserialization(tmp_path):
    import json
    from src.classification.milestone2 import load_classification
    (tmp_path / 'freeze.json').write_text(json.dumps(dict(candidate='x', artifact_sha256='wrong')))
    (tmp_path / 'classification.joblib').write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'):
        load_classification(tmp_path)


def test_text_checksums_survive_git_line_ending_conversion(tmp_path):
    from src.classification.milestone2 import checksum
    path = tmp_path / 'evidence.json'
    path.write_bytes(b'{"f1": 0.5}\r\n')
    expected = checksum(path)
    path.write_bytes(b'{"f1": 0.5}\n')
    assert checksum(path) == expected
    path.write_bytes(b'{"f1": 0.6}\n')
    assert checksum(path) != expected
    artifact = tmp_path / 'model.joblib'
    artifact.write_bytes(b'raw\r\n')
    raw = checksum(artifact)
    artifact.write_bytes(b'raw\n')
    assert checksum(artifact) != raw


def test_inference_round_trip(tmp_path):
    import joblib
    from src.classification.milestone2 import ROOT, predict_booking
    from src.settings import load_config
    from src.data.booking_input import validate_booking_input
    from src.features.policy import get_features
    from src.data.schema import INTEGER_COLUMNS
    from src.preprocessing.representations import build_model_pipeline
    from sklearn.linear_model import LogisticRegression
    config = load_config(ROOT / 'config.yaml')
    booking = {key: 1 if key in INTEGER_COLUMNS else 'A'
               for key in get_features('classification', config)}
    booking.update(ArrivalDateMonth='July', ArrivalDateYear=2016)
    X = validate_booking_input('classification', booking, config=config)
    X = pd.concat([X] * 4, ignore_index=True)
    pipeline = build_model_pipeline('classification', config, LogisticRegression())
    pipeline.fit(X, [0, 1, 0, 1])
    path = tmp_path / 'pipeline.joblib'
    joblib.dump(pipeline, path)
    restored = joblib.load(path)
    expected = predict_booking(pipeline, booking, config, .4)
    assert predict_booking(restored, dict(reversed(list(booking.items()))), config, .4) == expected
    assert expected['is_canceled'] == int(expected['cancellation_probability'] >= .4)
    with pytest.raises(ValueError):
        predict_booking(restored, dict(booking, IsCanceled=1), config, .4)
