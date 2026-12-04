"""Shared bounded grid/random searches. Owners supply model families and spaces."""

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
from joblib import parallel_config
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, ParameterGrid, ParameterSampler
from threadpoolctl import threadpool_limits

from src.evaluation.results import save_result
from src.preprocessing.representations import build_model_pipeline, prepare_estimator, representation_summary
from src.tuning.folds import TrainingData, fold_fingerprint, make_group_folds, validate_training_inputs
from src.tuning.protocol import load_protocol


@dataclass
class SearchOutcome:
    search: GridSearchCV
    record: dict

    @property
    def pipeline(self):
        """Best candidate refitted on eligible training only, never on validation/test."""
        return self.search.best_estimator_


def json_value(value):
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, np.ndarray):
        return [json_value(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Search evidence must not contain nonfinite values.")
        return value
    if hasattr(value, "rvs") and hasattr(value, "dist"):
        return {"distribution": value.dist.name, "args": json_value(value.args), "kwargs": json_value(value.kwds)}
    raise ValueError(f"Cannot serialize search setting of type {type(value).__name__}.")


def runtime_environment():
    result = {"python": platform.python_version()}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "matplotlib", "PyYAML", "seaborn", "threadpoolctl", "pytest"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def code_revision(project_root):
    root = Path(project_root)
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip())
        return {"revision": revision, "working_tree_dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"revision": None, "working_tree_dirty": None}


def run_search(data: TrainingData, estimator, parameter_space, *, config, project_root,
               model_family="linear", representation="original", pca_components=0.95,
               search_type="grid", n_iter=20, max_candidates=100,
               max_dense_bytes=256 * 1024 * 1024, require_dense=False,
               stage="tuned", command="Python API: src.tuning.search.run_search", output_path=None):
    """Evaluate owner-defined candidates on training CV and refit the winner there.

    A one-configuration baseline is supported, but is never called tuned.
    Random search samples a fixed candidate list with the protocol seed, then
    evaluates that list through GridSearchCV so every trial is preflighted.
    No validation/test evaluation or fitted-artifact writing happens here.
    """
    task = data.context["task"]
    protocol = load_protocol(config)
    validate_training_inputs(task, data.X, data.y, data.groups, config=config)
    if data.context.get("evaluation_pool") != "train":
        raise ValueError("Search input must come from the frozen training pool.")
    destination = None
    if output_path is not None:
        destination = Path(output_path)
        if not destination.is_absolute():
            destination = Path(project_root) / destination
        if destination.exists():
            raise FileExistsError("Use a new run path; shared search evidence is not overwritten.")
    if stage not in {"baseline", "tuned"}:
        raise ValueError("stage must be baseline or tuned.")
    if isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or max_candidates < 1:
        raise ValueError("max_candidates must be a positive integer.")
    if search_type == "grid":
        grid = ParameterGrid(parameter_space)
        if len(grid) > max_candidates:
            raise ValueError("Grid exceeds the declared candidate budget.")
        candidates = list(grid)
    elif search_type == "random":
        if isinstance(n_iter, bool) or not isinstance(n_iter, int) or not 1 <= n_iter <= max_candidates:
            raise ValueError("n_iter must fit the positive candidate budget.")
        candidates = list(ParameterSampler(parameter_space, n_iter=n_iter, random_state=protocol.seed))
    else:
        raise ValueError("search_type must be grid or random.")
    if not candidates or stage == "baseline" and len(candidates) != 1:
        raise ValueError("A baseline needs exactly one fixed configuration.")
    if stage == "tuned" and len({json.dumps(json_value(c), sort_keys=True) for c in candidates}) < 2:
        raise ValueError("Tuned results require at least two distinct searched configurations.")
    declared_space = json_value(parameter_space)
    pipeline = build_model_pipeline(task, config, estimator, model_family=model_family,
                                    representation=representation, pca_components=pca_components,
                                    max_dense_bytes=max_dense_bytes, require_dense=require_dense, seed=protocol.seed)
    for candidate in candidates:
        if any(not key.startswith("model__") and key not in {"reduce__n_components", "reduce__whiten"} for key in candidate):
            raise ValueError("Search model parameters or declared reducer settings; do not replace shared pipeline steps.")
        if any(key.startswith("model__") and key.split("__")[-1] in {"random_state", "n_jobs"} for key in candidate):
            raise ValueError("Seeds and worker counts are fixed protocol settings, not search parameters.")
        proposed = clone(pipeline).set_params(**candidate)
        prepare_estimator(task, proposed.named_steps["model"], protocol.seed)
    folds = make_group_folds(task, data.X, data.y, data.groups, protocol=protocol, config=config)
    explicit_grid = [{key: [value] for key, value in candidate.items()} for candidate in candidates]
    search = GridSearchCV(pipeline, explicit_grid, scoring=protocol.scoring(task), cv=folds,
                          refit=True, n_jobs=1, pre_dispatch=1, error_score="raise", return_train_score=False)
    started = perf_counter()
    with threadpool_limits(limits=1), parallel_config(n_jobs=1):
        search.fit(data.X, data.y)
    search_seconds = perf_counter() - started
    results = search.cv_results_
    trials = [{
        "parameters": json_value(results["params"][i]),
        "mean_cv_score": float(results["mean_test_score"][i]),
        "std_cv_score": float(results["std_test_score"][i]),
        "fold_scores": [float(results[f"split{fold}_test_score"][i]) for fold in range(len(folds))],
        "mean_fit_seconds": float(results["mean_fit_time"][i]),
        "mean_score_seconds": float(results["mean_score_time"][i]),
        "rank": int(results["rank_test_score"][i]),
    } for i in range(len(candidates))]
    scoring = protocol.scoring(task)
    best_score = float(search.best_score_)
    record = {
        "task": task, "model": type(estimator).__name__,
        "parameters": json_value(search.best_estimator_.named_steps["model"].get_params(deep=False)),
        "data_checksum": data.context["data_checksum"],
        "feature_policy_version": data.context["feature_policy_version"],
        "split_version": data.context["split_version"],
        "evaluation_subset": "training_cross_validation", "seed": protocol.seed,
        "metrics": {"primary_cv_score": best_score, **({"cv_mae": -best_score} if scoring == "neg_mean_absolute_error" else {})},
        "train_seconds": float(search.refit_time_), "search_seconds": float(search_seconds),
        "timing_notes": {"train_seconds": "Best full-training pipeline refit only", "search_seconds": "CV candidate evaluation plus best training refit"},
        "command": command, "figure_paths": [], "stage": stage,
        "test_set_evaluated": False, "validation_set_evaluated": False,
        "selection_complete": False,
        "features": list(data.X.columns), "model_family": model_family,
        "preprocessing": config["preprocessing"], "population": data.context,
        "protocol": protocol.as_dict(), "fold_fingerprint": fold_fingerprint(data.X, folds),
        "fold_strategy": "StratifiedGroupKFold" if task == "classification" else "GroupKFold",
        "scoring": scoring, "score_direction": "higher search score is better; negate neg_* errors for reporting",
        "search_type": search_type, "search_space": declared_space,
        "candidate_count": len(candidates), "cv_fit_count": len(candidates) * len(folds),
        "best_parameters": json_value(search.best_params_), "trials": trials,
        "representation": representation_summary(search.best_estimator_, representation),
        "environment": runtime_environment(), "code": code_revision(project_root),
        "classification_decision": ({"method": "estimator.predict; no threshold tuning",
                                      "positive_class": 1,
                                      "class_labels": search.best_estimator_.classes_.tolist()}
                                     if task == "classification" else None),
        "limitations": ["CV scores selected the best parameters and are development estimates, not unbiased final performance.",
                        "Scientific feature timing/population approvals remain recorded separately in reports/decisions.md.",
                        "No final candidate/threshold selection or final supervised test evaluation is performed by this utility."],
    }
    record = json_value(record)
    if destination is not None:
        save_result(record, destination, overwrite=False)
    return SearchOutcome(search, record)
