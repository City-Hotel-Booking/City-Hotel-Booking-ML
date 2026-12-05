import json
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from src.data.split import _group_hashes, _read_h2_shared
from src.features.policy import OFFICIAL_COLUMNS
from src.tuning import folds as module
from src.tuning.folds import fold_assignments, fold_fingerprint, make_group_folds
from src.tuning.protocol import DevelopmentProtocol, load_protocol


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_groups_coverage_positions_and_reproducibility(task, m2_data, m2_config):
    d = m2_data(task)
    first = make_group_folds(task, d.X, d.y, d.groups, config=m2_config)
    second = make_group_folds(task, d.X, d.y, d.groups, config=m2_config)
    seen = []
    for (train, held_out), (train2, held_out2) in zip(first, second):
        assert set(d.groups.iloc[train]).isdisjoint(d.groups.iloc[held_out])
        assert set(train).isdisjoint(held_out)
        assert set(train) | set(held_out) == set(range(len(d.X)))
        np.testing.assert_array_equal(train, train2)
        np.testing.assert_array_equal(held_out, held_out2)
        seen.extend(held_out)
        if task == "classification":
            assert set(d.y.iloc[held_out]) == {0, 1}
    assert sorted(seen) == list(range(len(d.X)))
    assignments = fold_assignments(d.X, first)
    assert assignments.index.equals(d.X.index)
    assert assignments.groupby(d.groups).nunique().eq(1).all()
    assert fold_fingerprint(d.X, first) == fold_fingerprint(d.X, second)


@pytest.mark.parametrize("kind", ["groups_reversed", "target_reversed", "duplicate_ids", "outcome", "missing_group", "invalid_ids", "one_class", "too_few_groups"])
def test_bad_alignment_identity_and_population_fail(kind, m2_data, m2_config):
    d = m2_data()
    X, y, groups = d.X.copy(), d.y.copy(), d.groups.copy()
    if kind == "groups_reversed": groups = groups.iloc[::-1]
    if kind == "target_reversed": y = y.iloc[::-1]
    if kind == "duplicate_ids": X.index = [100] * len(X)
    if kind == "outcome": X["IsCanceled"] = y
    if kind == "missing_group": groups.iloc[0] = None
    if kind == "invalid_ids": X.index = y.index = groups.index = np.arange(len(X)) + .5
    if kind == "one_class": y[:] = 0
    if kind == "too_few_groups": groups[:] = "one"
    with pytest.raises(ValueError):
        make_group_folds("classification", X, y, groups, config=m2_config)


def test_conflicting_group_labels_are_rejected(m2_data, m2_config):
    d = m2_data()
    d.y.iloc[0] = 1 - d.y.iloc[0]
    with pytest.raises(ValueError, match="conflicting"):
        make_group_folds("classification", d.X, d.y, d.groups, config=m2_config)


@pytest.mark.parametrize("settings", [{"n_splits": 1}, {"n_splits": True}, {"seed": -1},
                                      {"search_n_jobs": -1}, {"search_n_jobs": 2},
                                      {"final_fit": "test"}, {"protocol_version": "unknown"},
                                      {"classification_scoring": "not-a-scorer"}])
def test_invalid_protocol_is_rejected(settings):
    with pytest.raises(ValueError):
        DevelopmentProtocol(**settings)


def test_protocol_rejects_unknown_config(m2_config):
    m2_config["evaluation"]["silent_typo"] = 1
    with pytest.raises(ValueError, match="Unknown"):
        load_protocol(m2_config)


@pytest.fixture
def grouped_source(tmp_path, m2_config):
    rows = []
    for i in range(9):
        row = {name: "x" for name in OFFICIAL_COLUMNS}
        row.update(IsCanceled=str(i % 2), LeadTime=str(i), Company="  NULL ")
        rows.extend([row.copy(), row.copy()])
    source = tmp_path / "H2.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    manifest = pd.DataFrame({"row_id": range(18), "split": np.repeat(["train", "validation", "test"], 6)})
    out = tmp_path / "evidence"
    out.mkdir()
    manifest.to_csv(out / "split_manifest.csv", index=False)
    metadata = {"split_version": "fixture-v1", "data_checksum_sha256": sha256(source.read_bytes()).hexdigest(),
                "grouping": "M1 raw-token rule"}
    (out / "split_metadata.json").write_text(json.dumps(metadata))
    m2_config["data"]["raw_path"] = "H2.csv"
    m2_config["paths"]["data_outputs"] = "evidence"
    m2_config["decisions"]["split_version"] = "fixture-v1"
    return tmp_path, m2_config, source, manifest


def test_public_groups_reuse_exact_m1_normalization(grouped_source):
    root, config, source, _ = grouped_source
    groups = module.get_duplicate_groups(root, config=config)
    assert groups.tolist() == _group_hashes(_read_h2_shared(source))
    assert groups.index.tolist() == list(range(18))
    assert groups.iloc[0] == groups.iloc[1]
    assert groups.nunique() == 9


def test_groups_fail_on_source_change_and_outer_crossing(grouped_source):
    root, config, source, manifest = grouped_source
    original = source.read_bytes()
    source.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="checksum"):
        module.get_duplicate_groups(root, config=config)
    source.write_bytes(original)
    manifest.loc[1, "split"] = "validation"
    manifest.to_csv(root / "evidence" / "split_manifest.csv", index=False)
    with pytest.raises(ValueError, match="cross"):
        module.get_duplicate_groups(root, config=config)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_loader_requests_train_only_and_aligns_finite_population(task, m2_data, m2_config, tmp_path, monkeypatch):
    d = m2_data(task)
    if task == "regression": d.y.iloc[0] = np.nan
    calls = []
    def task_data(given_task, root, split, *, config):
        calls.append(split)
        assert given_task == task and split == "train"
        return d.X, d.y
    monkeypatch.setattr(module, "get_task_data", task_data)
    monkeypatch.setattr(module, "get_duplicate_groups", lambda *args, **kwargs: d.groups.iloc[::-1])
    output = tmp_path / "evidence"
    output.mkdir()
    m2_config["paths"]["data_outputs"] = "evidence"
    (output / "split_metadata.json").write_text(json.dumps({"split_version": "fixture", "data_checksum_sha256": "a" * 64,
                                                          "grouping": "M1 raw-token rule"}))
    loaded = module.load_training_data(task, tmp_path, config=m2_config)
    assert calls == ["train"]
    assert loaded.X.index.equals(loaded.groups.index) and loaded.X.index.equals(loaded.y.index)
    assert loaded.context["excluded_nonfinite_adr"] == (1 if task == "regression" else 0)
    assert "group_id" not in loaded.X and "row_id" not in loaded.X
