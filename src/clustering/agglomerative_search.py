"""Training-only hierarchy search and K-Means comparison on identical bookings."""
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
from scipy.cluster.hierarchy import cut_tree, dendrogram, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from src.clustering.baseline import evaluate, profiles
from src.data.prepare import get_task_data
from src.features.policy import get_features
from src.preprocessing.builders import build_preprocessor
from src.settings import load_config


def run(config, root, output):
    if output.exists():
        raise FileExistsError(f"Preserving existing results: {output}")
    X, target = get_task_data("clustering", root, "train", config=config)
    if target is not None or set(X) & {"IsCanceled", "ADR", "ReservationStatus", "ReservationStatusDate"}:
        raise ValueError("Outcome labels cannot enter clustering.")
    if list(X) != get_features("clustering", config) or not X.index.is_unique or len(X) <= 6:
        raise ValueError("Expected policy features and unique training row IDs.")
    seed = int(config["project"]["random_seed"])
    positions = np.sort(np.random.default_rng(seed).choice(len(X), min(5000, len(X)), replace=False))
    sample = X.iloc[positions]
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame({"row_id": sample.index}).to_csv(output / "comparison_sample.csv", index=False)
    records, notes, plotted = [], {}, {}
    with threadpool_limits(limits=1):
        # Preserve the representation learned on all training rows in earlier runs.
        preprocessor = build_preprocessor("clustering", config, model_family="distance")
        Z = preprocessor.fit_transform(X)[positions]
        if not np.isfinite(Z).all():
            raise ValueError("Prepared representation must be finite.")

        def record(algorithm, method, k, labels, seconds):
            scores, metric_notes, metric_ids = evaluate(Z, labels, seed)
            counts = np.bincount(labels, minlength=k)
            name = f"{algorithm}_{method}_k{k}"
            records.append({"algorithm": algorithm, "linkage": method, "k": k,
                            "stage": "baseline" if k == 3 and method in {"ward", "none"} else "search",
                            **scores, "actual_clusters": len(np.unique(labels)),
                            "minimum_share": float(counts.min()/len(sample)),
                            "maximum_share": float(counts.max()/len(sample)),
                            "fit_seconds": seconds})
            notes[name] = metric_notes
            summary, categories = profiles(sample, labels)
            summary.to_csv(output / f"{name}_profiles.csv", index=False)
            categories.to_csv(output / f"{name}_categories.csv", index=False)
            if k in {3, 4} and method in {"ward", "none"}:
                plotted[name] = labels.copy()
            return metric_ids

        for method in ["ward", "complete", "average"]:
            start = perf_counter()
            tree = linkage(Z, method=method, metric="euclidean", optimal_ordering=False)
            tree_seconds = perf_counter()-start
            for k in range(2, 7):
                start = perf_counter()
                labels = cut_tree(tree, n_clusters=k).ravel()
                cut_seconds = perf_counter()-start
                metric_ids = record("agglomerative", method, k, labels, tree_seconds+cut_seconds)
            fig, ax = plt.subplots(figsize=(12, 5))
            dendrogram(tree, truncate_mode="lastp", p=30, show_leaf_counts=True, ax=ax)
            ax.set(title=f"{method.title()} hierarchy: {len(sample):,} training bookings (last 30 branches)",
                   xlabel="Truncated branches; parentheses show booking counts", ylabel="Linkage merge height")
            fig.tight_layout()
            fig.savefig(output / f"dendrogram_{method}.png", dpi=160)
            plt.close(fig)
            print(f"Completed {method}: K=2 through 6", flush=True)
        for k in range(2, 7):
            model = KMeans(n_clusters=k, n_init=10, random_state=seed, max_iter=300,
                           tol=1e-4, algorithm="lloyd", init="k-means++")
            start = perf_counter()
            labels = model.fit_predict(Z)
            seconds = perf_counter()-start
            record("kmeans", "none", k, labels, seconds)
        pca = PCA(n_components=2, svd_solver="full")
        coordinates = pca.fit_transform(Z)
    pd.DataFrame({"row_id": sample.index.to_numpy()[metric_ids]}).to_csv(output / "silhouette_sample.csv", index=False)
    table = pd.DataFrame(records)
    table.to_csv(output / "comparison.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (name, labels) in zip(axes.flat, plotted.items()):
        ax.scatter(coordinates[:, 0], coordinates[:, 1], c=labels, s=5, alpha=0.35, cmap="tab10", rasterized=True)
        ax.set(title=name, xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})", ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    fig.suptitle("Same sampled bookings and PCA coordinates; cluster IDs arbitrary")
    fig.tight_layout()
    fig.savefig(output / "comparison_pca.png", dpi=160)
    plt.close(fig)
    metadata = {"effective_config": config, "features": list(X), "training_rows": len(X),
                "sample_rows": len(sample), "seed": seed, "k_values": list(range(2, 7)),
                "linkages": ["ward", "complete", "average"], "distance": "euclidean",
                "baseline": "Ward linkage, K=3; same-sample K-Means K=3 reference",
                "data_sha256": hashlib.sha256((root/config["data"]["raw_path"]).read_bytes()).hexdigest(),
                "preprocessor_fit_population": "all frozen training rows; reused for sample comparisons",
                "model_fit_population": "fixed uniform sample without replacement of training rows",
                "silhouette_population": "same fixed uniform sample of up to 3000 comparison bookings for every model",
                "davies_bouldin_population": "all comparison bookings; not all training bookings",
                "hierarchy_implementation": "scipy linkage, cut_tree; full tree once per linkage",
                "timing": "Hierarchy fit_seconds includes full tree construction plus cut; tree reused across K. K-Means fit only.",
                "pca": {"fit_population": "comparison sample", "purpose": "visualization only", "explained_variance_ratio": pca.explained_variance_ratio_.tolist()},
                "command": [sys.executable, "-m", "src.clustering.agglomerative_search", *sys.argv[1:]],
                "environment": {"python": platform.python_version(), **{n: version(n) for n in ("numpy", "pandas", "scikit-learn", "scipy", "matplotlib")}},
                "metric_notes": notes, "validation_or_test_used": False, "final_model_selected": False,
                "limitations": ["Sample scores are not directly comparable with earlier full-training fits.",
                                "No hierarchy subsampling stability analysis yet.",
                                "Hierarchy has no native predict operation for new bookings.",
                                "High scores may reflect tiny groups or outliers; inspect profiles and sizes.",
                                "Inherited split uses outcome stratification and all-source-field duplicate grouping."]}
    (output / "experiment.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    run(load_config(root / args.config), root, root / args.output)
