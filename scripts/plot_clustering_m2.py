"""Recreate selected comparison labels and visualize them in identical PCA axes."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from src.clustering.complete import ALGORITHMS, assess, fit_labels
from src.data.prepare import get_task_data
from src.settings import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/clustering_m2/final_20261209"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/clustering_m2/final_20261209"))
    args = parser.parse_args()
    output, artifacts = ROOT/args.output, ROOT/args.artifacts
    result = json.loads((output/"results.json").read_text())
    config = result["effective_config"]
    X, target = get_task_data("clustering", ROOT, "train", config=config)
    assert target is None
    ids = pd.read_csv(output/"comparison_sample.csv").row_id
    pipeline = joblib.load(artifacts/"assignment_pipeline.joblib")
    with threadpool_limits(limits=1):
        shared = pipeline.named_steps["preprocess"].transform(X.loc[ids])
        for representation in ["shared", "bounded3"]:
            if representation == "bounded3":
                from src.clustering.representation import BoundedNumeric
                names = pipeline.named_steps["preprocess"].get_feature_names_out()
                indices = tuple(i for i, n in enumerate(names) if n.startswith("numeric__"))
                Z = BoundedNumeric(indices=indices).fit_transform(shared)
            else:
                Z = shared
            pca = PCA(n_components=2, svd_solver="full")
            coordinates = pca.fit_transform(Z)
            fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharex=True, sharey=True)
            for column, algorithm in enumerate(ALGORITHMS):
                for row, stage in enumerate(["baseline", "optimized"]):
                    ax = axes[row, column]
                    chosen = next((r for r in result["baseline_and_optimized"] if r["algorithm"]==algorithm and r["representation"]==representation and r["stage"]==stage), None)
                    ax.set(title=f"{algorithm}: {stage}", xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})", ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
                    if chosen is None:
                        ax.text(0.5, 0.5, "No eligible candidate", transform=ax.transAxes, ha="center")
                        continue
                    labels, _, _, converged, _ = fit_labels(algorithm, chosen["parameters"], Z, 42)
                    scores, _ = assess(Z, labels, chosen["n_clusters"], converged, 42)
                    for metric, value in chosen["metrics"].items():
                        assert value is None or np.isclose(scores["metrics"][metric], value, atol=1e-10)
                    for label in np.unique(labels):
                        mask = labels == label
                        ax.scatter(coordinates[mask, 0], coordinates[mask, 1], s=5, alpha=.3, label=str(label), rasterized=True)
                    ax.legend(title="ID", markerscale=2)
            fig.suptitle(f"{representation}: same 5,000 bookings; PCA for display only; IDs arbitrary")
            fig.tight_layout()
            path = output/f"{representation}_comparison_pca.png"
            if path.exists():
                raise FileExistsError(f"Preserving existing figure: {path}")
            fig.savefig(path, dpi=150)
            plt.close(fig)
            print(f"Saved {path.name}; labels and scores reproduced.")


if __name__ == "__main__":
    main()
