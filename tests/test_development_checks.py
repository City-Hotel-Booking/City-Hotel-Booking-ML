import json
from pathlib import Path

import pandas as pd
import pytest

from src.tuning import checks


def test_real_check_runner_structure_uses_training_folds_only(m2_data, m2_config, tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    source = tmp_path / "data/H2.csv"
    source.write_text("synthetic source; not used for model experiments")
    output = tmp_path / "outputs/data"
    output.mkdir(parents=True)
    (output / "split_manifest.csv").write_text("preserved synthetic membership")
    (output / "split_metadata.json").write_text("preserved synthetic metadata")
    (tmp_path / "requirements.txt").write_text("numpy==0.0.0\n")
    (tmp_path / "requirements-dev.txt").write_text("-r requirements.txt\n")
    example = Path(__file__).resolve().parents[1] / "docs/examples/booking.json"
    (tmp_path / "docs/examples").mkdir(parents=True)
    (tmp_path / "docs/examples/booking.json").write_bytes(example.read_bytes())
    calls = []
    def training(task, root, *, config):
        calls.append(task)
        return m2_data(task)
    monkeypatch.setattr(checks, "load_training_data", training)
    m2_config["paths"]["data_outputs"] = "outputs/data"
    report = checks.run_checks(m2_config, tmp_path)
    assert calls == ["regression", "classification"]
    assert report["integrity_status"] == "PASS"
    assert report["status"] == "ENVIRONMENT_MISMATCH"
    assert report["protected_files_unchanged"] is True
    assert report["model_estimators_fitted"] is False
    assert report["test_set_evaluated"] is False and report["validation_set_evaluated"] is False
    assert len(report["tasks"]["classification"]["folds"]) == 3
    for fold in report["tasks"]["classification"]["folds"]:
        assert fold["group_overlap"] == 0
        assert fold["representations"]["lda"]["train_shape"][1] == 1
        assert fold["representations"]["pca"]["retained_variance"] >= .95
    manifest = pd.read_csv(tmp_path / "outputs/evaluation_m2/fold_manifest.csv")
    assert manifest.columns.tolist() == ["row_id", "regression_fold", "classification_fold"]
    assert manifest.row_id.tolist() == m2_data().X.index.tolist()
    assert json.loads((tmp_path / "outputs/evaluation_m2/verification.json").read_text())["environment"]["mismatches"]["numpy"]["expected"] == "0.0.0"
    assert source.read_text() == "synthetic source; not used for model experiments"
    with pytest.raises(FileExistsError):
        checks.run_checks(m2_config, tmp_path)
