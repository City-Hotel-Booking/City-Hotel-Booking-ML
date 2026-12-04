"""Shared synthetic M2 fixtures; these are not hotel experiment evidence."""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.policy import get_features
from src.preprocessing.builders import NUMERIC_COLUMNS
from src.settings import load_config
from src.tuning.folds import TrainingData


@pytest.fixture
def m2_config():
    config = copy.deepcopy(load_config(Path(__file__).resolve().parents[1] / "config.yaml"))
    config["evaluation"]["n_splits"] = 3
    return config


@pytest.fixture
def m2_data(m2_config):
    def make(task="classification"):
        group_numbers = np.repeat(np.arange(48), 2)
        labels = group_numbers % 2
        X = pd.DataFrame(index=pd.Index(np.arange(100, 196), name="row_id"))
        for name in get_features(task, m2_config):
            X[name] = group_numbers % 5 if name in NUMERIC_COLUMNS else np.where(labels, "A", "B")
        X["LeadTime"] = group_numbers.astype(float) + 1
        X["Children"] = (group_numbers % 3).astype(float)
        X.loc[[100, 101], "Children"] = np.nan
        X["IsRepeatedGuest"] = labels
        y = pd.Series(labels if task == "classification" else 50 + group_numbers * .7 + labels * 2,
                      index=X.index, name="IsCanceled" if task == "classification" else "ADR")
        groups = pd.Series([f"group-{n:03}" for n in group_numbers], index=X.index, name="group_id")
        return TrainingData(X, y, groups, {"task": task, "evaluation_pool": "train",
                            "data_checksum": "a" * 64, "split_version": "synthetic-v1",
                            "feature_policy_version": m2_config["decisions"]["feature_policy_version"],
                            "population": "synthetic-only"})
    return make
