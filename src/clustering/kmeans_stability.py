"""Measure initialization stability on the same frozen training bookings."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from src.clustering.baseline import evaluate
from src.data.prepare import get_task_data
from src.features.policy import get_features
from src.preprocessing.builders import build_preprocessor
from src.settings import load_config


def run(config, root, output):
    if output.exists():
        raise FileExistsError(f"Preserving existing results; choose another folder: {output}")
    X, target = get_task_data("clustering", root, "train", config=config)
    if target is not None or set(X) & {"IsCanceled", "ADR", "ReservationStatus", "ReservationStatusDate"}:
        raise ValueError("Clustering must not use outcomes.")
    if list(X) != get_features("clustering", config) or not X.index.is_unique or len(X) <= 5:
        raise ValueError("Expected unique training bookings and current policy features.")
    seeds = [42, 7, 21, 84, 123]
    sample_seed = int(config["project"]["random_seed"])
    records, pairs, summary, notes = [], [], [], {}
    output.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=1):
        Z = build_preprocessor("clustering", config, model_family="distance").fit_transform(X)
        if not np.isfinite(Z).all():
            raise ValueError("Prepared representation must be finite.")
        for k in [2, 3, 4, 5]:
            assignments = {}
            for seed in seeds:
                model = KMeans(n_clusters=k, n_init=10, random_state=seed,
                               init="k-means++", max_iter=300, tol=1e-4, algorithm="lloyd")
                start = perf_counter()
                labels = model.fit_predict(Z)
                seconds = perf_counter() - start
                scores, metric_notes, sample_ids = evaluate(Z, labels, sample_seed)
                counts = np.bincount(labels, minlength=k)
                assignments[seed] = labels
                records.append({"k": k, "seed": seed, **scores,
                                "inertia": float(model.inertia_), "fit_seconds": seconds,
                                "actual_clusters": len(np.unique(labels)),
                                "minimum_share": float(counts.min() / len(X)),
                                "maximum_share": float(counts.max() / len(X)),
                                "converged_before_limit": bool(model.n_iter_ < model.max_iter)})
                notes[f"{k}/{seed}"] = metric_notes
            scores_ari = []
            for a, b in combinations(seeds, 2):
                ari = float(adjusted_rand_score(assignments[a], assignments[b]))
                scores_ari.append(ari)
                pairs.append({"k": k, "seed_a": a, "seed_b": b, "ari": ari})
            runs = [r for r in records if r["k"] == k]
            row = {"k": k, "mean_ari": float(np.mean(scores_ari)), "minimum_ari": min(scores_ari),
                   "mean_silhouette": float(np.mean([r["silhouette"] for r in runs])),
                   "mean_davies_bouldin": float(np.mean([r["davies_bouldin"] for r in runs])),
                   "smallest_share_across_runs": min(r["minimum_share"] for r in runs),
                   "largest_share_across_runs": max(r["maximum_share"] for r in runs)}
            summary.append(row)
            print(f"K={k}: mean ARI={row['mean_ari']:.6f}, minimum ARI={row['minimum_ari']:.6f}", flush=True)
    pd.DataFrame(records).to_csv(output / "runs.csv", index=False)
    pd.DataFrame(pairs).to_csv(output / "pairwise_ari.csv", index=False)
    pd.DataFrame(summary).to_csv(output / "summary.csv", index=False)
    pd.DataFrame({"row_id": X.index.to_numpy()[sample_ids]}).to_csv(output / "silhouette_sample.csv", index=False)
    metadata = {"seeds": seeds, "k_values": [2, 3, 4, 5], "n_init": 10,
                "fixed_parameters": {key: value for key, value in model.get_params().items() if key not in {"n_clusters", "random_state"}},
                "effective_config": config, "features": list(X), "input_shape": list(X.shape),
                "transformed_shape": list(Z.shape), "metric_notes": notes,
                "data_sha256": hashlib.sha256((root / config["data"]["raw_path"]).read_bytes()).hexdigest(),
                "training_row_ids_sha256": hashlib.sha256(np.asarray(X.index, dtype="<i8").tobytes()).hexdigest(),
                "ari_population": "all frozen training rows; all 10 seed pairs per K",
                "silhouette_sample_seed": sample_seed, "silhouette_sample_rows": len(sample_ids),
                "validation_or_test_used": False,
                "command": [sys.executable, "-m", "src.clustering.kmeans_stability", *sys.argv[1:]],
                "environment": {"python": platform.python_version(), **{n: version(n) for n in ("numpy", "pandas", "scikit-learn", "scipy")}},
                "limitations": ["Initialization stability only; no resampling or out-of-time stability tested.",
                                "High stability does not establish useful business groups.",
                                "Inherited training split uses outcome stratification and all-source-field grouping.",
                                "No final K is selected by this experiment."]}
    (output / "experiment.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    run(load_config(root / args.config), root, root / args.output)
