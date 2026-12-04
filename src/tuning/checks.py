"""Verify real-H2 training CV and representations without model/test evaluation."""

import argparse
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.data.booking_input import validate_booking_input
from src.preprocessing.representations import build_model_pipeline
from src.settings import load_config
from src.tuning.folds import fold_assignments, fold_fingerprint, load_training_data, make_group_folds
from src.tuning.protocol import load_protocol
from src.tuning.search import code_revision


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def environment_check(root: Path) -> dict:
    expected = {"python": "3.13.6"}
    for name in ("requirements.txt", "requirements-dev.txt"):
        for line in (root / name).read_text(encoding="utf-8").splitlines():
            if "==" in line and not line.lstrip().startswith("#"):
                package, pinned = line.strip().split("==", 1)
                expected[package] = pinned
    actual = {"python": platform.python_version()}
    for package in expected.keys() - {"python"}:
        try:
            actual[package] = version(package)
        except PackageNotFoundError:
            actual[package] = None
    mismatches = {name: {"expected": pinned, "actual": actual[name]}
                  for name, pinned in expected.items() if actual[name] != pinned}
    return {"status": "PASS" if not mismatches else "MISMATCH", "expected": expected,
            "actual": actual, "mismatches": mismatches}


def _finite(values):
    return bool(np.isfinite(values.data if hasattr(values, "toarray") else values).all())


def run_checks(config: dict, root: Path, *, output_dir: Path | None = None) -> dict:
    """Check each real training fold; estimator steps are removed before fitting."""
    root = Path(root)
    output = Path(output_dir) if output_dir is not None else Path("outputs/evaluation_m2")
    if not output.is_absolute():
        output = root / output
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh output directory to preserve prior verification evidence.")
    protocol = load_protocol(config)
    protected = [root / config["data"]["raw_path"],
                 root / config["paths"]["data_outputs"] / "split_manifest.csv",
                 root / config["paths"]["data_outputs"] / "split_metadata.json"]
    before = {str(path.relative_to(root)): sha256(path.read_bytes()).hexdigest() for path in protected}
    fold_table = None
    tasks = {}
    started = perf_counter()
    example = json.loads((root / "docs" / "examples" / "booking.json").read_text(encoding="utf-8"))
    for task in ("regression", "classification"):
        data = load_training_data(task, root, config=config)
        folds = make_group_folds(task, data.X, data.y, data.groups, protocol=protocol, config=config)
        assignments = fold_assignments(data.X, folds).rename(f"{task}_fold")
        frame = assignments.to_frame()
        fold_table = frame if fold_table is None else fold_table.join(frame, how="outer")
        task_record = {"context": data.context, "duplicate_groups": int(data.groups.nunique()),
                       "fold_fingerprint": fold_fingerprint(data.X, folds), "folds": []}
        for number, (training, held_out) in enumerate(folds):
            fold_record = {"fold": number, "train_rows": len(training), "held_out_rows": len(held_out),
                           "group_overlap": len(set(data.groups.iloc[training]) & set(data.groups.iloc[held_out])),
                           "representations": {}}
            if task == "classification":
                fold_record["class_counts"] = {
                    subset: {str(label): int((data.y.iloc[ids] == label).sum()) for label in (0, 1)}
                    for subset, ids in (("train", training), ("held_out", held_out))}
            for representation in (("original", "pca") if task == "regression" else ("original", "pca", "lda")):
                dummy = DummyClassifier() if task == "classification" else DummyRegressor()
                full = build_model_pipeline(task, config, dummy, representation=representation, seed=protocol.seed)
                transform = Pipeline(full.steps[:-1])
                with threadpool_limits(limits=1):
                    Z_train = transform.fit_transform(data.X.iloc[training], data.y.iloc[training])
                    Z_held_out = transform.transform(data.X.iloc[held_out])
                    probe = validate_booking_input(task, example, config=config)
                    Z_probe = transform.transform(probe)
                if not (_finite(Z_train) and _finite(Z_held_out) and _finite(Z_probe)):
                    raise ValueError("A fold representation produced nonfinite data.")
                if Z_train.shape[1] != Z_held_out.shape[1] or Z_probe.shape[1] != Z_train.shape[1]:
                    raise ValueError("Transform width changed on held-out/application data.")
                details = {"train_shape": list(Z_train.shape), "held_out_shape": list(Z_held_out.shape),
                           "booking_input_compatible": True, "finite": True}
                reducer = transform.named_steps["reduce"]
                if representation == "pca":
                    details["explained_variance_ratio"] = reducer.explained_variance_ratio_.tolist()
                    details["retained_variance"] = float(reducer.explained_variance_ratio_.sum())
                if representation == "lda" and Z_train.shape[1] != 1:
                    raise ValueError("Binary LDA must produce one discriminant component.")
                fold_record["representations"][representation] = details
            task_record["folds"].append(fold_record)
        tasks[task] = task_record
    after = {str(path.relative_to(root)): sha256(path.read_bytes()).hexdigest() for path in protected}
    if before != after:
        raise ValueError("Source or frozen assignment evidence changed during verification.")
    environment = environment_check(root)
    report = {"status": "PASS" if environment["status"] == "PASS" else "ENVIRONMENT_MISMATCH",
              "integrity_status": "PASS", "protocol": protocol.as_dict(), "tasks": tasks,
              "environment": environment, "code": code_revision(root),
              "protected_file_hashes": before, "protected_files_unchanged": True,
              "model_estimators_fitted": False, "validation_set_evaluated": False,
              "test_set_evaluated": False, "verification_seconds": perf_counter() - started,
              "scope": "Training-fold transformation/integrity verification, not owner model-comparison evidence."}
    output.mkdir(parents=True, exist_ok=True)
    fold_table.index.name = "row_id"
    fold_table.sort_index().to_csv(output / "fold_manifest.csv")
    (output / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/evaluation_m2"))
    args = parser.parse_args()
    report = run_checks(load_config(PROJECT_ROOT / args.config), PROJECT_ROOT, output_dir=PROJECT_ROOT / args.output_dir)
    print(json.dumps({"status": report["status"], "environment": report["environment"]["status"],
                      "tasks": list(report["tasks"]), "test_set_evaluated": False}, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
