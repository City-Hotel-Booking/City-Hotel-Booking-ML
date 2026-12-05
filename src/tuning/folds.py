"""Frozen-source duplicate groups and training-only, row-aligned CV folds."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from src.data.prepare import get_task_data, load_manifest
from src.data.split import _file_sha256, _group_hashes, _read_h2_shared
from src.features.policy import get_features
from src.settings import load_config
from src.tuning.protocol import DevelopmentProtocol, load_protocol, require_supervised


@dataclass(frozen=True)
class TrainingData:
    X: pd.DataFrame
    y: pd.Series
    groups: pd.Series
    context: dict


def get_duplicate_groups(project_root: Path, *, config: dict | None = None) -> pd.Series:
    """Return hashes indexed by source row_id, using the unchanged M1 raw-token rule.

    Reading all source fields here establishes identity/group membership only.
    Neither these hashes nor source outcomes enter any model inputs.
    """
    root = Path(project_root)
    config = config if config is not None else load_config(root / "config.yaml")
    output = root / config["paths"]["data_outputs"]
    metadata = json.loads((output / "split_metadata.json").read_text(encoding="utf-8"))
    if metadata["split_version"] != config["decisions"]["split_version"]:
        raise ValueError("Split version differs from the frozen manifest.")
    source_path = root / config["data"]["raw_path"]
    if _file_sha256(source_path) != metadata["data_checksum_sha256"]:
        raise ValueError("H2 source checksum differs from the frozen manifest.")
    source = _read_h2_shared(source_path)
    manifest = load_manifest(root, config=config).set_index("row_id")
    if len(source) != len(manifest) or set(source["row_id"]) != set(manifest.index):
        raise ValueError("Source row IDs do not match the frozen manifest.")
    groups = pd.Series(_group_hashes(source), index=source["row_id"].to_numpy(), name="group_id")
    groups.index.name = "row_id"
    membership = pd.DataFrame({"group": groups, "split": manifest["split"]})
    if membership.groupby("group")["split"].nunique().gt(1).any():
        raise ValueError("Duplicate groups cross the frozen outer subsets.")
    return groups


def load_training_data(task: str, project_root: Path, *, config: dict | None = None) -> TrainingData:
    """Load frozen training only; finite-ADR filtering preserves source identity."""
    require_supervised(task)
    root = Path(project_root)
    config = config if config is not None else load_config(root / "config.yaml")
    X, y = get_task_data(task, root, "train", config=config)
    if y is None or not X.index.equals(y.index):
        raise ValueError("Training features and targets must be aligned.")
    original_rows = len(X)
    y = pd.to_numeric(y, errors="raise")
    if task == "regression":
        if config["decisions"]["adr_population"] != "all_bookings_with_finite_adr":
            raise ValueError("Review and implement a changed ADR population before CV.")
        finite = np.isfinite(y.to_numpy(dtype=float, na_value=np.nan))
        X, y = X.loc[finite].copy(), y.loc[finite].astype(float)
    else:
        if y.isna().any() or not y.isin([0, 1]).all():
            raise ValueError("Classification requires nonmissing binary labels.")
        y = y.astype(int)
    groups = get_duplicate_groups(root, config=config).loc[X.index].copy()
    metadata_path = root / config["paths"]["data_outputs"] / "split_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return TrainingData(X, y, groups, {
        "task": task,
        "data_checksum": metadata["data_checksum_sha256"],
        "split_version": metadata["split_version"],
        "feature_policy_version": config["decisions"]["feature_policy_version"],
        "evaluation_pool": "train",
        "source_training_rows": original_rows,
        "eligible_training_rows": len(X),
        "excluded_nonfinite_adr": original_rows - len(X),
        "population": "all_bookings_with_finite_adr" if task == "regression" else "all_valid_binary_training_labels",
        "scientific_status": "provisional snapshot features; see reports/decisions.md",
        "grouping": metadata["grouping"],
    })


def validate_training_inputs(task, X, y, groups, *, config=None):
    require_supervised(task)
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series) or not isinstance(groups, pd.Series):
        raise ValueError("Use a DataFrame and row-indexed target/group Series.")
    if X.empty or not X.index.is_unique or X.columns.duplicated().any():
        raise ValueError("Training rows/columns must be nonempty and unique.")
    if not X.index.equals(y.index) or not X.index.equals(groups.index):
        raise ValueError("X, y and groups must have identical ordered source row IDs.")
    ids = pd.to_numeric(X.index, errors="coerce")
    if not np.isfinite(ids).all() or (ids < 0).any() or (ids % 1 != 0).any():
        raise ValueError("Source row IDs must be nonnegative integers.")
    if list(X.columns) != get_features(task, config):
        raise ValueError("Inputs must match the active feature policy in order; IDs/outcomes stay outside X.")
    if groups.isna().any() or not groups.map(lambda value: isinstance(value, str) and bool(value)).all():
        raise ValueError("Every training row needs a nonempty string group ID.")
    numeric_y = pd.to_numeric(y, errors="raise").to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(numeric_y).all():
        raise ValueError("Targets must be finite.")
    if task == "classification" and set(numeric_y) != {0, 1}:
        raise ValueError("Classification training requires both binary classes 0 and 1.")


def make_group_folds(task: str, X: pd.DataFrame, y: pd.Series, groups: pd.Series,
                     *, protocol: DevelopmentProtocol | None = None, config: dict | None = None) -> list:
    """Return positional folds; every group stays intact, every row is held out once."""
    validate_training_inputs(task, X, y, groups, config=config)
    protocol = protocol or load_protocol(config or {})
    if groups.nunique() < protocol.n_splits:
        raise ValueError("Too few distinct duplicate groups for the requested folds.")
    if task == "classification":
        by_group = pd.DataFrame({"group": groups, "label": y})
        if by_group.groupby("group")["label"].nunique().gt(1).any():
            raise ValueError("A frozen duplicate group contains conflicting labels.")
        if by_group.drop_duplicates("group").groupby("label").size().min() < protocol.n_splits:
            raise ValueError("Each class needs at least n_splits distinct groups.")
        splitter = StratifiedGroupKFold(protocol.n_splits, shuffle=True, random_state=protocol.seed)
    else:
        splitter = GroupKFold(protocol.n_splits, shuffle=True, random_state=protocol.seed)
    folds = list(splitter.split(X, y, groups))
    coverage = np.zeros(len(X), dtype=int)
    for train, held_out in folds:
        if len(train) < 2 or len(held_out) < 2:
            raise ValueError("Each fold needs at least two training and held-out rows.")
        if set(groups.iloc[train]) & set(groups.iloc[held_out]):
            raise ValueError("Duplicate groups cross CV boundaries.")
        if task == "classification" and (y.iloc[train].nunique() != 2 or y.iloc[held_out].nunique() != 2):
            raise ValueError("Each classification fold must contain both classes; review the fold count.")
        coverage[held_out] += 1
    if not np.all(coverage == 1):
        raise ValueError("CV held-out coverage must include each training row exactly once.")
    return folds


def fold_assignments(X: pd.DataFrame, folds: list) -> pd.Series:
    assignments = np.full(len(X), -1, dtype=int)
    for number, (_, held_out) in enumerate(folds):
        assignments[held_out] = number
    return pd.Series(assignments, index=X.index, name="fold")


def fold_fingerprint(X: pd.DataFrame, folds: list) -> str:
    assignments = fold_assignments(X, folds).sort_index()
    payload = [[int(row), int(fold)] for row, fold in assignments.items()]
    return sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
