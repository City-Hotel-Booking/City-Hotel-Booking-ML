"""M2 clustering: paired representations, unsupervised search, stability and artifacts.

All learning and selection use the unchanged frozen training subset. This is
not an outcome-independent population claim or a supervised final evaluation.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import warnings
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, dendrogram, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.clustering.baseline import evaluate, profiles
from src.clustering.representation import BoundedNumeric, ClusteringSchema, validate_clustering_bookings
from src.data.prepare import get_task_data
from src.evaluation.results import save_result
from src.features.policy import get_features
from src.preprocessing.builders import build_preprocessor


REPRESENTATIONS = ("shared", "bounded3")
ALGORITHMS = ("kmeans", "agglomerative", "gmm")
BASELINES = {"kmeans": {"n_clusters": 3},
             "agglomerative": {"n_clusters": 3, "linkage": "ward"},
             "gmm": {"n_components": 3, "covariance_type": "diag", "reg_covar": 0.001}}
PROTOCOL = {
    "comparison_rows": 5000, "metric_rows": 3000, "seed": 42,
    "representations": list(REPRESENTATIONS), "numeric_bound": 3.0,
    "kmeans": {"n_clusters": list(range(2, 9)), "n_init": 10},
    "agglomerative": {"n_clusters": list(range(2, 7)), "linkage": ["ward", "complete", "average"]},
    "gmm": {"n_components": list(range(2, 7)), "covariance_type": ["diag", "tied"], "reg_covar": [0.001, 0.01], "n_init": 3, "max_iter": 300},
    "eligibility": "converged; all requested clusters populated; smallest share >=1%; largest <=95%; finite silhouette and DB",
    "ranking": "maximize sampled silhouette, then minimize Davies-Bouldin, then fewer clusters, then serialized parameters",
    "stability": {"seeds": [42, 7, 21, 84, 123], "hierarchy_subsample_seeds": [7, 21, 84],
                  "hierarchy_fraction": 0.8, "mean_ari_preference": 0.7},
    "selection": "best eligible stable optimized candidate across representations; native-predict assignment model selected separately if hierarchy wins",
}


def write_json(value, path):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_for(algorithm, parameters, seed):
    if algorithm == "kmeans":
        return KMeans(**parameters, n_init=10, random_state=seed, max_iter=300, tol=1e-4, algorithm="lloyd")
    if algorithm == "gmm":
        return GaussianMixture(**parameters, n_init=3, max_iter=300, random_state=seed, init_params="kmeans")
    raise ValueError(f"No native assignment estimator for {algorithm}.")


def ranked(records):
    return sorted(records, key=lambda r: (-r["metrics"]["silhouette"], r["metrics"]["davies_bouldin"],
                                          r["n_clusters"], json.dumps(r["parameters"], sort_keys=True)))


def assess(Z, labels, requested, converged, seed):
    metrics, notes, sample_ids = evaluate(Z, labels, seed, sample_size=PROTOCOL["metric_rows"])
    counts = np.bincount(labels, minlength=requested)
    actual = len(np.unique(labels))
    smallest, largest = float(counts.min()/len(labels)), float(counts.max()/len(labels))
    eligible = (converged and actual == requested and smallest >= 0.01 and largest <= 0.95
                and all(v is not None and np.isfinite(v) for v in metrics.values()))
    return {"metrics": metrics, "metric_notes": notes, "n_clusters": actual,
            "cluster_sizes": counts.tolist(), "minimum_share": smallest,
            "maximum_share": largest, "converged": converged, "eligible": bool(eligible)}, sample_ids


def fit_labels(algorithm, parameters, Z, seed):
    start = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if algorithm == "agglomerative":
            tree = linkage(Z, method=parameters["linkage"], metric="euclidean")
            labels = cut_tree(tree, n_clusters=parameters["n_clusters"]).ravel()
            estimator, converged = tree, True
        else:
            estimator = model_for(algorithm, parameters, seed)
            labels = estimator.fit_predict(Z)
            converged = bool(estimator.converged_) if algorithm == "gmm" else bool(estimator.n_iter_ < estimator.max_iter)
    return labels, estimator, perf_counter()-start, converged, [str(w.message) for w in caught]


def stability(algorithm, parameters, Z, labels):
    """Seed agreement for native models; overlapping 80% subsamples for hierarchy."""
    detail, ari = [], []
    if algorithm == "agglomerative":
        membership = []
        for seed in PROTOCOL["stability"]["hierarchy_subsample_seeds"]:
            ids = np.sort(np.random.default_rng(seed).choice(len(Z), int(0.8*len(Z)), replace=False))
            sublabels, _, _, _, _ = fit_labels(algorithm, parameters, Z[ids], seed)
            score = float(adjusted_rand_score(labels[ids], sublabels))
            detail.append({"seed": seed, "kind": "reference_vs_subsample", "rows": len(ids), "ari": score})
            ari.append(score)
            membership.append((ids, sublabels))
        for (i, a), (j, b) in combinations(enumerate(membership), 2):
            common, ia, ib = np.intersect1d(a[0], b[0], return_indices=True)
            score = float(adjusted_rand_score(a[1][ia], b[1][ib]))
            detail.append({"subsamples": [i, j], "kind": "overlapping_subsamples", "rows": len(common), "ari": score})
            ari.append(score)
        kind = "subsampling; preprocessing fixed on full training (not an end-to-end resampling study)"
    else:
        runs = {42: labels}
        for seed in PROTOCOL["stability"]["seeds"][1:]:
            runs[seed], _, _, _, _ = fit_labels(algorithm, parameters, Z, seed)
        for a, b in combinations(runs, 2):
            score = float(adjusted_rand_score(runs[a], runs[b]))
            detail.append({"seed_a": a, "seed_b": b, "ari": score})
            ari.append(score)
        kind = "initialization; same comparison bookings, not temporal or population stability"
    return {"method": kind, "mean_ari": float(np.mean(ari)), "minimum_ari": min(ari), "comparisons": detail}


def flatten(record):
    return {"representation": record["representation"], "algorithm": record["algorithm"],
            "stage": record["stage"], "parameters": json.dumps(record["parameters"], sort_keys=True),
            **record["metrics"], "n_clusters": record["n_clusters"],
            "minimum_share": record["minimum_share"], "maximum_share": record["maximum_share"],
            "eligible": record["eligible"], "converged": record["converged"],
            "fit_seconds": record["train_seconds"],
            "stability_mean_ari": record.get("stability", {}).get("mean_ari")}


def run(config, root, output, artifacts):
    root, output, artifacts = Path(root), Path(output), Path(artifacts)
    if output.exists() or artifacts.exists():
        raise FileExistsError("Use new output and artifact directories; previous runs are preserved.")
    X, target = get_task_data("clustering", root, "train", config=config)
    if target is not None or set(X) & {"IsCanceled", "ADR", "ReservationStatus", "ReservationStatusDate"}:
        raise ValueError("Clustering must not receive outcomes.")
    if list(X) != get_features("clustering", config) or not X.index.is_unique or len(X) < 100:
        raise ValueError("Expected policy inputs, unique training row IDs and at least 100 rows.")
    output.mkdir(parents=True, exist_ok=False)
    artifacts.mkdir(parents=True, exist_ok=False)
    # Save the declared protocol before computing any new model scores.
    write_json(PROTOCOL, output / "protocol.json")
    seed = PROTOCOL["seed"]
    positions = np.sort(np.random.default_rng(seed).choice(len(X), min(PROTOCOL["comparison_rows"], len(X)), replace=False))
    sample = X.iloc[positions]
    pd.DataFrame({"row_id": sample.index}).to_csv(output / "comparison_sample.csv", index=False)
    source_hash = digest(root / config["data"]["raw_path"])
    environment = {"python": platform.python_version(), **{n: version(n) for n in ("numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "joblib", "PyYAML", "threadpoolctl")}}
    features = list(X)
    all_trials, selected, fitted, data_by_rep = [], [], {}, {}
    with threadpool_limits(limits=1):
        preprocessing_start = perf_counter()
        shared = build_preprocessor("clustering", config, model_family="distance")
        shared_Z = shared.fit_transform(X)
        preprocess_seconds = perf_counter()-preprocessing_start
        if not np.isfinite(shared_Z).all():
            raise ValueError("Nonfinite training representation.")
        numeric_ids = tuple(i for i, name in enumerate(shared.get_feature_names_out()) if name.startswith("numeric__"))
        bounded = BoundedNumeric(indices=numeric_ids, limit=3.0).fit(shared_Z)
        bounded_Z = bounded.transform(shared_Z)
        pd.DataFrame([{"feature": name, "training_values_beyond_bound": int((np.abs(shared_Z[:, i]) > 3).sum()),
                       "max_absolute_standardized_value": float(np.abs(shared_Z[:, i]).max())}
                      for i, name in enumerate(shared.get_feature_names_out()) if i in numeric_ids]).to_csv(output / "outlier_sensitivity.csv", index=False)
        numeric_raw = [f for f in ["Adults", "Children", "Babies", "LeadTime", "IsRepeatedGuest"] if f in X]
        write_json({f: {"maximum": float(pd.to_numeric(X[f]).max()), "missing": int(X[f].isna().sum())} for f in numeric_raw}, output / "training_input_diagnostics.json")
        for representation, full_Z in [("shared", shared_Z), ("bounded3", bounded_Z)]:
            Z = full_Z[positions]
            data_by_rep[representation] = full_Z
            for algorithm in ALGORITHMS:
                candidates = []
                if algorithm == "kmeans":
                    parameters_list = [{"n_clusters": k} for k in PROTOCOL[algorithm]["n_clusters"]]
                elif algorithm == "gmm":
                    parameters_list = [{"n_components": k, "covariance_type": covariance, "reg_covar": regularizer}
                                       for k in PROTOCOL[algorithm]["n_components"]
                                       for covariance in PROTOCOL[algorithm]["covariance_type"]
                                       for regularizer in PROTOCOL[algorithm]["reg_covar"]]
                else:
                    parameters_list = [{"n_clusters": k, "linkage": method}
                                       for method in PROTOCOL[algorithm]["linkage"] for k in PROTOCOL[algorithm]["n_clusters"]]
                trees = {}
                for parameters in parameters_list:
                    key = parameters.get("linkage")
                    if algorithm == "agglomerative" and key in trees:
                        tree, seconds_tree = trees[key]
                        start = perf_counter()
                        labels = cut_tree(tree, n_clusters=parameters["n_clusters"]).ravel()
                        seconds = seconds_tree+perf_counter()-start
                        estimator, converged, warning_text = tree, True, []
                    else:
                        labels, estimator, seconds, converged, warning_text = fit_labels(algorithm, parameters, Z, seed)
                        if algorithm == "agglomerative":
                            trees[key] = (estimator, seconds)
                    requested = parameters.get("n_clusters", parameters.get("n_components"))
                    assessed, metric_ids = assess(Z, labels, requested, converged, seed)
                    record = {"representation": representation, "algorithm": algorithm,
                              "parameters": parameters, "train_seconds": seconds, **assessed, "warnings": warning_text}
                    if algorithm == "gmm":
                        record["likelihood_diagnostics"] = {"aic": float(estimator.aic(Z)), "bic": float(estimator.bic(Z)), "n_iter": int(estimator.n_iter_)}
                    candidates.append(record)
                    all_trials.append(record)
                    fitted[(representation, algorithm, json.dumps(parameters, sort_keys=True))] = (labels, estimator)
                baseline = next(r for r in candidates if r["parameters"] == BASELINES[algorithm])
                eligible = [r for r in candidates if r["eligible"]]
                best = ranked(eligible)[0] if eligible else None
                # Keep baseline even if it fails the declared size/convergence rules.
                for stage, chosen in [("baseline", baseline), ("optimized", best)]:
                    if chosen is None:
                        continue
                    record = {**chosen, "stage": stage}
                    labels, estimator = fitted[(representation, algorithm, json.dumps(chosen["parameters"], sort_keys=True))]
                    record["stability"] = stability(algorithm, chosen["parameters"], Z, labels)
                    selected.append(record)
                    stem = f"{representation}_{algorithm}_{stage}"
                    summary, categories = profiles(sample, labels)
                    summary.to_csv(output / f"{stem}_profiles.csv", index=False)
                    categories.to_csv(output / f"{stem}_categories.csv", index=False)
                    if algorithm == "agglomerative":
                        fig, ax = plt.subplots(figsize=(11, 4))
                        dendrogram(estimator, truncate_mode="lastp", p=30, ax=ax, show_leaf_counts=True)
                        ax.set(title=f"{representation}: {stage}, {chosen['parameters']}; {len(Z):,} bookings", xlabel="Last 30 branches; parentheses show counts", ylabel="Linkage merge height")
                        fig.tight_layout(); fig.savefig(output / f"{stem}_dendrogram.png", dpi=150); plt.close(fig)
                print(f"{representation}/{algorithm}: {len(candidates)} trials; optimized={None if best is None else best['parameters']}", flush=True)
        # Geometry and stability are preferences, not supervised prediction accuracy.
        optimized = [r for r in selected if r["stage"] == "optimized" and r["eligible"]]
        if not optimized:
            raise ValueError("No eligible model. Trials are retained in memory only; revise the declared protocol explicitly.")
        stable = [r for r in optimized if r["stability"]["mean_ari"] >= PROTOCOL["stability"]["mean_ari_preference"]]
        winner = ranked(stable or optimized)[0]
        native = [r for r in optimized if r["algorithm"] in {"kmeans", "gmm"}]
        native_stable = [r for r in native if r["stability"]["mean_ari"] >= 0.7]
        assignment = ranked(native_stable or native)[0] if native else None
        if assignment is None:
            raise ValueError("No eligible native assignment model.")
        def identity(r):
            return {key: r[key] for key in ["representation", "algorithm", "parameters", "metrics", "stability"]}
        selection = {"analysis_winner": identity(winner), "assignment_model": identity(assignment),
                     "stable_candidate_available": bool(stable), "native_stable_candidate_available": bool(native_stable),
                     "reason": PROTOCOL["selection"], "optimized_slots_without_eligible_candidate": [f"{rep}/{alg}" for rep in REPRESENTATIONS for alg in ALGORITHMS if not any(r["representation"]==rep and r["algorithm"]==alg and r["stage"]=="optimized" for r in selected)]}
        write_json(selection, output / "selection.json")
        # Full-population refits of the chosen native parameters are separate from sample comparison scores.
        full_records = []
        for record in [r for r in optimized if r["representation"] == assignment["representation"] and r["algorithm"] in {"kmeans", "gmm"}]:
            full_Z = data_by_rep[record["representation"]]
            labels, estimator, seconds, converged, warning_text = fit_labels(record["algorithm"], record["parameters"], full_Z, seed)
            assessed, full_metric_ids = assess(full_Z, labels, record["n_clusters"], converged, seed)
            full_record = {**record, **assessed, "train_seconds": seconds, "warnings": warning_text, "stage": "full_training_refit"}
            full_records.append(full_record)
            stem = f"full_{record['representation']}_{record['algorithm']}"
            summary, categories = profiles(X, labels)
            summary.to_csv(output / f"{stem}_profiles.csv", index=False)
            categories.to_csv(output / f"{stem}_categories.csv", index=False)
            pd.DataFrame({"row_id": X.index.to_numpy()[full_metric_ids]}).to_csv(output / f"{stem}_metric_sample.csv", index=False)
            if record["algorithm"] == assignment["algorithm"]:
                steps = [("schema", ClusteringSchema(tuple(features)).fit(X)), ("preprocess", shared)]
                if record["representation"] == "bounded3":
                    steps.append(("bound", bounded))
                pipeline = Pipeline([*steps, ("model", estimator)])
                joblib.dump(pipeline, artifacts / "assignment_pipeline.joblib")
                reloaded = joblib.load(artifacts / "assignment_pipeline.joblib")
                probe = X.iloc[:25]
                if not np.array_equal(pipeline.predict(probe), reloaded.predict(probe)):
                    raise ValueError("Artifact reload changed assignments.")
                if not assessed["eligible"]:
                    raise ValueError("Selected assignment model failed full-training eligibility; do not publish an artifact as final.")
                pd.DataFrame({"row_id": X.index, "cluster": labels}).to_csv(artifacts / "training_assignments.csv", index=False)
                final_record = full_record
                pca = PCA(n_components=2, svd_solver="full").fit(full_Z)
                plot_ids = np.sort(np.random.default_rng(seed+1).choice(len(X), min(10000, len(X)), replace=False))
                coordinates = pca.transform(full_Z[plot_ids])
                joblib.dump(pca, artifacts / "visualization_pca.joblib")
                fig, axes = plt.subplots(1, 2, figsize=(13, 5))
                for cluster in np.unique(labels):
                    mask = labels[plot_ids] == cluster
                    axes[0].scatter(coordinates[mask, 0], coordinates[mask, 1], s=5, alpha=0.3, label=str(cluster))
                axes[0].set(title="Final assignment model: training-only PCA view", xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})", ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
                axes[0].legend(title="Cluster ID")
                axes[1].bar(summary.cluster.astype(str), summary["size"])
                axes[1].set(title="Full training cluster sizes", xlabel="Arbitrary cluster ID", ylabel="Bookings")
                fig.tight_layout(); fig.savefig(output / "final_clusters.png", dpi=160); plt.close(fig)
                pca_info = {"explained_variance_ratio": pca.explained_variance_ratio_.tolist(), "plot_rows": len(plot_ids), "fit_rows": len(X), "used_for_clustering": False}
        pd.DataFrame([flatten(r) for r in selected]).to_csv(output / "comparison.csv", index=False)
        pd.DataFrame([flatten(r) for r in full_records]).to_csv(output / "full_training_comparison.csv", index=False)
        pd.DataFrame({"row_id": sample.index.to_numpy()[metric_ids]}).to_csv(output / "metric_sample.csv", index=False)
        for representation in REPRESENTATIONS:
            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            for algorithm in ALGORITHMS:
                rows = [r for r in selected if r["representation"]==representation and r["algorithm"]==algorithm]
                for ax, metric in zip(axes, ["silhouette", "davies_bouldin"]):
                    ax.plot([r["stage"] for r in rows], [r["metrics"][metric] for r in rows], marker="o", label=algorithm)
                    ax.set(title=metric); ax.legend()
            fig.suptitle(f"{representation}: identical comparison bookings; missing optimized = no eligible trial")
            fig.tight_layout(); fig.savefig(output / f"{representation}_metrics.png", dpi=160); plt.close(fig)
        for record in selected:
            stem = f"{record['representation']}_{record['algorithm']}_{record['stage']}"
            result = {"task": "clustering", "model": record["algorithm"], **record,
                      "data_checksum": source_hash, "feature_policy_version": config["decisions"]["feature_policy_version"],
                      "split_version": config["decisions"]["split_version"], "evaluation_subset": "train_comparison_sample",
                      "seed": seed, "command": "python " + __import__("shlex").join(["main.py", *sys.argv[1:]]) if Path(sys.argv[0]).name == "main.py" else "programmatic run(config, root, output, artifacts)",
                      "figure_paths": [str((output/f"{record['representation']}_metrics.png").relative_to(root)).replace("\\", "/")],
                      "features": features, "row_counts": {"train": len(X), "comparison": len(sample)},
                      "effective_config": config, "environment": environment}
            save_result(result, output / f"{stem}_metrics.json", overwrite=False)
        artifact_info = {"algorithm": assignment["algorithm"], "representation": assignment["representation"],
                         "parameters": assignment["parameters"], "features": features,
                         "data_checksum": source_hash, "feature_policy_version": config["decisions"]["feature_policy_version"],
                         "split_version": config["decisions"]["split_version"], "training_rows": len(X),
                         "environment": environment, "pipeline_sha256": digest(artifacts/"assignment_pipeline.joblib"),
                         "reload_consistency_verified": True, "selection_output": output.relative_to(root).as_posix()}
        write_json(artifact_info, artifacts / "metadata.json")
        try:
            revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            revision = "unavailable"
        write_json({"trials": all_trials, "baseline_and_optimized": selected, "full_training_refits": full_records,
                    "selection": selection, "final_assignment": final_record, "pca": pca_info,
                    "environment": environment, "base_revision": revision, "code_state": "local working tree; see source checksums",
                    "source_checksums": {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
                    "effective_config": config, "data_checksum": source_hash,
                    "features": features, "training_rows": len(X), "comparison_rows": len(sample),
                    "preprocess_seconds": preprocess_seconds,
                    "training_row_ids_sha256": hashlib.sha256(np.asarray(X.index, dtype="<i8").tobytes()).hexdigest(),
                    "validation_or_test_used": False, "raw_rows_removed": 0,
                    "limitations": ["Selection and scores are training-development evidence, not unbiased predictive accuracy.",
                                    "Shared manifest is outcome-stratified and duplicate-grouped on all source fields.",
                                    "Booking-entry semantics remain provisional for a later snapshot.",
                                    "Bounded3 changes distance weighting; original representation is retained as sensitivity evidence.",
                                    "Hierarchy and initialization ARI measure different perturbations and are not identical quantities.",
                                    "No unique customer identifier; groups describe bookings, not identified people."]}, output / "results.json")
    print(pd.DataFrame([flatten(r) for r in selected]).to_string(index=False))
    print(json.dumps({"analysis_winner": winner["algorithm"], "representation": winner["representation"], "assignment_model": assignment["algorithm"], "output": str(output)}, indent=2))


def view(output):
    path = Path(output) / "results.json"
    if not path.is_file():
        raise FileNotFoundError("Run clustering first, or choose the directory containing results.json.")
    results = json.loads(path.read_text(encoding="utf-8"))
    print(pd.DataFrame([flatten(r) for r in results["baseline_and_optimized"]]).to_string(index=False))
    print(json.dumps(results["selection"], indent=2))


def predict(input_path, output_path, artifacts):
    artifacts, output_path = Path(artifacts), Path(output_path)
    if output_path.exists():
        raise FileExistsError("Choose a new assignment output file; existing predictions are preserved.")
    metadata = json.loads((artifacts / "metadata.json").read_text(encoding="utf-8"))
    path = artifacts / "assignment_pipeline.joblib"
    if digest(path) != metadata["pipeline_sha256"]:
        raise ValueError("Saved pipeline checksum differs from its metadata.")
    frame = pd.read_csv(input_path, dtype=object)
    cleaned = validate_clustering_bookings(frame, metadata["features"])
    pipeline = joblib.load(path)
    with threadpool_limits(limits=1):
        labels = pipeline.predict(cleaned)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame({"input_row": np.arange(len(labels)), "cluster": labels,
                           "algorithm": metadata["algorithm"], "representation": metadata["representation"]})
    with output_path.open("x", encoding="utf-8", newline="") as stream:
        result.to_csv(stream, index=False)
    print(f"Assigned {len(labels)} bookings using the saved {metadata['algorithm']} pipeline; no retraining.")
