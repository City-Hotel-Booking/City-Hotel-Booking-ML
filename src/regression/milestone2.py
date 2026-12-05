"""Paula's M2 ADR experiments. Run from the repository root."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from threadpoolctl import threadpool_limits

from src.data.booking_input import validate_booking_input
from src.data.prepare import get_task_data
from src.evaluation.results import save_result
from src.settings import load_config
from src.tuning.folds import load_training_data
from src.tuning.search import run_search

ROOT = Path(__file__).resolve().parents[2]
RULE = "Minimum frozen validation MAE across declared rows; ties use declaration order."
COMMAND = "python -m src.regression.milestone2 develop"


def candidates():
    linear = LinearRegression()
    forest = RandomForestRegressor(n_estimators=40, min_samples_leaf=5, max_features=0.7)
    boost = HistGradientBoostingRegressor(loss="absolute_error", early_stopping=False)
    for key, model, family, dense, grid in [
        ("linear", linear, "linear", False, {"model__fit_intercept": [True, False]}),
        ("forest", forest, "tree", False, {"model__min_samples_leaf": [2, 10]}),
        ("boost", boost, "tree", True, {"model__max_leaf_nodes": [15, 63]}),
    ]:
        for stage, space in [("baseline", {}), ("tuned", grid)]:
            yield f"{key}_{stage}", model, family, dense, space, stage, "original"
    yield "linear_pca", linear, "linear", False, {}, "baseline", "pca"


def eligible(root, config, subset):
    X, y = get_task_data("regression", root, subset, config=config)
    keep = np.isfinite(y)
    return X.loc[keep], y.loc[keep]


def evaluate(pipeline, X, y):
    prediction = pipeline.predict(X)
    errors = np.abs(y.to_numpy() - prediction)
    worst = int(np.argmax(errors))
    return dict(mae=float(mean_absolute_error(y, prediction)),
                rmse=float(root_mean_squared_error(y, prediction)), r2=float(r2_score(y, prediction)),
                rows=len(y), negative_predictions=int((prediction < 0).sum()),
                worst_row=int(y.index[worst]), worst_actual=float(y.iloc[worst]),
                worst_prediction=float(prediction[worst]))


def predict_booking(pipeline, booking, config):
    row = validate_booking_input("regression", booking, config=config)
    return float(pipeline.predict(row)[0])


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_regression(directory):
    """Load a trusted local handoff and verify its frozen pipeline identity."""
    directory = Path(directory)
    freeze = json.loads((directory / "freeze.json").read_text(encoding="utf-8"))
    artifact = directory / "regression.joblib"
    if checksum(artifact) != freeze["artifact_sha256"]:
        raise ValueError("Regression artifact differs from the frozen model")
    return joblib.load(artifact)


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def develop(root, out, config):
    out.mkdir(parents=True, exist_ok=False)
    data = load_training_data("regression", root, config=config)
    X, y = eligible(root, config, "validation")
    rows = []
    best = None
    for name, model, family, dense, space, stage, representation in candidates():
        outcome = run_search(data, model, space, config=config, project_root=root,
                             model_family=family, representation=representation,
                             require_dense=dense, stage=stage, command=COMMAND)
        cv = outcome.record
        save_result(cv, out / f"{name}_cv.json", overwrite=False)
        metrics = evaluate(outcome.pipeline, X, y)
        record = dict(cv, evaluation_subset="validation", metrics=metrics,
                      validation_set_evaluated=True, selection_rule=RULE)
        save_result(record, out / f"{name}_validation.json", overwrite=False)
        rows.append(dict(candidate=name, cv_mae=cv["metrics"]["cv_mae"],
                         fit_seconds=cv["train_seconds"], **metrics))
        if best is None or metrics["mae"] < best[0]:
            best = (metrics["mae"], name, outcome.pipeline)
    table = pd.DataFrame(rows)
    table.to_csv(out / "comparison.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    ax = table.set_index("candidate")[["cv_mae", "mae"]].rename(
        columns={"cv_mae": "Training CV", "mae": "Validation"}).plot.barh()
    ax.set_xlabel("Mean absolute ADR error")
    ax.figure.tight_layout()
    ax.figure.savefig(out / "comparison.png")
    plt.close(ax.figure)
    _, name, pipeline = best
    artifact = out / "regression.joblib"
    joblib.dump(pipeline, artifact, compress=3)
    restored = joblib.load(artifact)
    np.testing.assert_array_equal(pipeline.predict(X), restored.predict(X))
    examples = []
    for booking in json.loads(X.head(3).to_json(orient="records")):
        examples.append(dict(booking=booking, predicted_adr=predict_booking(restored, booking, config)))
    write_json(out / "freeze.json", dict(candidate=name, selection_rule=RULE, fit_pool="train",
               features=list(X.columns), artifact_sha256=checksum(artifact), examples=examples,
               validation_record_sha256=checksum(out / f"{name}_validation.json")))


def final(root, out, config):
    destination = out / "final_test.json"
    if destination.exists():
        raise FileExistsError(destination)
    freeze = json.loads((out / "freeze.json").read_text())
    artifact = out / "regression.joblib"
    record_path = out / (freeze["candidate"] + "_validation.json")
    if checksum(artifact) != freeze["artifact_sha256"] or checksum(record_path) != freeze["validation_record_sha256"]:
        raise ValueError("Frozen pipeline or selection record changed")
    record = json.loads(record_path.read_text())
    pipeline = load_regression(out)
    if record["feature_policy_version"] != config["decisions"]["feature_policy_version"]:
        raise ValueError("Feature policy differs from the frozen record")
    if record["split_version"] != config["decisions"]["split_version"]:
        raise ValueError("Split version differs from the frozen record")
    X, y = eligible(root, config, "test")
    if list(X.columns) != freeze["features"]:
        raise ValueError("Input order differs from the frozen record")
    record.update(evaluation_subset="test", metrics=evaluate(pipeline, X, y),
                  stage="final", selection_complete=True, test_set_evaluated=True,
                  command="python -m src.regression.milestone2 final", freeze=freeze,
                  limitations=["H2 is a later snapshot; booking-entry field timing is provisional.",
                               "Group-random test performance does not measure future-period drift."])
    save_result(record, destination, overwrite=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["develop", "final"])
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/regression_m2")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        (develop if args.stage == "develop" else final)(
            ROOT, args.output.resolve(), load_config(ROOT / "config.yaml"))
