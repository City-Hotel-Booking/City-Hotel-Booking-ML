"""Compare cluster counts on the unchanged, frozen training representation.

Run: python -m src.clustering.kmeans_search --output outputs/clustering_m2/kmeans_search
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from src.clustering.baseline import evaluate, profiles
from src.data.prepare import get_task_data
from src.features.policy import get_features
from src.preprocessing.builders import build_preprocessor
from src.settings import load_config


def run(config, root, output):
    """Keep one representation and one silhouette sample across all nine fits."""
    if output.exists():
        raise FileExistsError(f"Choose a new output folder; preserving existing run: {output}")
    X, target = get_task_data("clustering", root, "train", config=config)
    forbidden = {"IsCanceled", "ADR", "ReservationStatus", "ReservationStatusDate"}
    if target is not None or forbidden.intersection(X.columns):
        raise ValueError("Outcome columns must not enter clustering.")
    if list(X.columns) != get_features("clustering", config) or not X.index.is_unique:
        raise ValueError("Expected policy features and unique source row IDs.")
    if len(X) <= 10:
        raise ValueError("K=2 through 10 requires more than 10 training rows.")
    output.mkdir(parents=True, exist_ok=False)
    seed = int(config["project"]["random_seed"])
    records, notes = [], {}
    with threadpool_limits(limits=1):
        preprocessor = build_preprocessor("clustering", config, model_family="distance")
        Z = preprocessor.fit_transform(X)
        if not np.isfinite(Z).all():
            raise ValueError("Prepared representation must be finite.")
        for k in range(2, 11):
            model = KMeans(n_clusters=k, n_init=10, max_iter=300, tol=1e-4,
                           algorithm="lloyd", init="k-means++", random_state=seed)
            start = perf_counter()
            labels = model.fit_predict(Z)
            fit_seconds = perf_counter() - start
            scores, metric_notes, sample_ids = evaluate(Z, labels, seed)
            counts = np.bincount(labels, minlength=k)
            record = {"k": k, **scores, "inertia": float(model.inertia_),
                      "fit_seconds": fit_seconds, "actual_clusters": len(np.unique(labels)),
                      "minimum_share": float(counts.min() / len(X)),
                      "maximum_share": float(counts.max() / len(X)),
                      "n_iter": int(model.n_iter_),
                      "converged_before_limit": bool(model.n_iter_ < model.max_iter)}
            records.append(record)
            notes[str(k)] = metric_notes
            summary, categories = profiles(X, labels)
            summary.to_csv(output / f"k{k}_profiles.csv", index=False)
            categories.to_csv(output / f"k{k}_categories.csv", index=False)
            print(f"K={k}: silhouette={scores['silhouette']}, DB={scores['davies_bouldin']:.4f}", flush=True)
    table = pd.DataFrame(records)
    table.to_csv(output / "comparison.csv", index=False)
    pd.DataFrame({"row_id": X.index.to_numpy()[sample_ids]}).to_csv(output / "silhouette_sample.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, field, title in zip(axes, ["silhouette", "davies_bouldin", "inertia"],
                               ["Silhouette (higher is better)", "Davies–Bouldin (lower is better)", "Inertia (inspect elbow)"]):
        ax.plot(table.k, table[field], marker="o")
        ax.set(xlabel="Number of clusters K", title=title, xticks=range(2, 11))
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "k_comparison.png", dpi=160)
    plt.close(fig)
    metadata = {"algorithm": "KMeans", "k_values": list(range(2, 11)),
                "fixed_parameters": {key: value for key, value in model.get_params().items() if key != "n_clusters"},
                "effective_config": config, "input_shape": list(X.shape), "transformed_shape": list(Z.shape),
                "training_row_ids_sha256": hashlib.sha256(np.asarray(X.index, dtype="<i8").tobytes()).hexdigest(),
                "data_sha256": hashlib.sha256((root / config["data"]["raw_path"]).read_bytes()).hexdigest(),
                "features": list(X.columns), "seed": seed, "subset": "train",
                "silhouette_sample": {"rows": len(sample_ids), "seed": seed, "shared_across_k": True},
                "davies_bouldin_population": "all frozen training rows",
                "validation_or_test_used": False, "metric_notes": notes,
                "command": [sys.executable, "-m", "src.clustering.kmeans_search", *sys.argv[1:]],
                "environment": {"python": platform.python_version(), **{name: version(name) for name in ("numpy", "pandas", "scikit-learn", "scipy")}},
                "selection": "No final K selected; inspect metrics, profiles and stability before freezing.",
                "limitations": ["Training geometry only; not predictive accuracy.",
                                "Inherited split uses outcome stratification and all-source-field duplicate grouping.",
                                "Rare standardized features can dominate distances; inspect small-cluster profiles.",
                                "One seed per K in this comparison; stability remains to be checked."]}
    (output / "experiment.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[2]
    config_path = args.config if args.config.is_absolute() else project_root / args.config
    output_path = args.output if args.output.is_absolute() else project_root / args.output
    run(load_config(config_path), project_root, output_path)
