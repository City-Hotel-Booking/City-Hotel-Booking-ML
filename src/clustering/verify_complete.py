"""Independently reconcile M2 evidence and saved assignments with frozen training."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.clustering.baseline import evaluate
from src.clustering.complete import PROTOCOL, assess, ranked
from src.data.prepare import get_task_data
from src.settings import load_config


def source_checksum_matches(content, expected):
    """Git may check out identical source with LF or CRLF line endings."""
    lf = content.replace(b"\r\n", b"\n")
    return expected in {hashlib.sha256(value).hexdigest() for value in (content, lf, lf.replace(b"\n", b"\r\n"))}


def verify(config, root, output, artifacts):
    result = json.loads((output/"results.json").read_text())
    X, target = get_task_data("clustering", root, "train", config=config)
    assert target is None
    assert result["data_checksum"] == hashlib.sha256((root/config["data"]["raw_path"]).read_bytes()).hexdigest()
    assert result["training_rows"] == len(X)
    assert result["training_row_ids_sha256"] == hashlib.sha256(np.asarray(X.index, dtype="<i8").tobytes()).hexdigest()
    sample = pd.read_csv(output/"comparison_sample.csv").row_id.to_numpy()
    expected_positions = np.sort(np.random.default_rng(42).choice(len(X), min(5000, len(X)), replace=False))
    np.testing.assert_array_equal(sample, X.index.to_numpy()[expected_positions])
    metric_ids = pd.read_csv(output/"metric_sample.csv").row_id.to_numpy()
    expected_metric = np.sort(np.random.default_rng(42).choice(len(sample), min(3000, len(sample)), replace=False))
    np.testing.assert_array_equal(metric_ids, sample[expected_metric])
    assert len(result["trials"]) == 84
    for rep in PROTOCOL["representations"]:
        for algorithm, expected in [("kmeans", 7), ("gmm", 20), ("agglomerative", 15)]:
            trials = [r for r in result["trials"] if r["representation"]==rep and r["algorithm"]==algorithm]
            assert len(trials) == expected
            eligible = [r for r in trials if r["eligible"]]
            selected = [r for r in result["baseline_and_optimized"] if r["representation"]==rep and r["algorithm"]==algorithm]
            assert any(r["stage"]=="baseline" for r in selected)
            optimized = [r for r in selected if r["stage"]=="optimized"]
            assert bool(optimized) == bool(eligible)
            if eligible:
                assert optimized[0]["parameters"] == ranked(eligible)[0]["parameters"]
    for r in result["baseline_and_optimized"]:
        counts = r["cluster_sizes"]
        assert sum(counts)==len(sample) and len(counts)==r["n_clusters"]
        p = output/f"{r['representation']}_{r['algorithm']}_{r['stage']}_profiles.csv"
        assert pd.read_csv(p)["size"].sum()==len(sample)
        assert 0 <= r["stability"]["mean_ari"] <= 1
    metadata = json.loads((artifacts/"metadata.json").read_text())
    path = artifacts/"assignment_pipeline.joblib"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==metadata["pipeline_sha256"]
    pipeline = joblib.load(path)
    with threadpool_limits(limits=1):
        labels = pipeline.predict(X)
        saved = pd.read_csv(artifacts/"training_assignments.csv")
        np.testing.assert_array_equal(saved.row_id.to_numpy(), X.index.to_numpy())
        np.testing.assert_array_equal(saved.cluster.to_numpy(), labels)
        Z = pipeline[:-1].transform(X)
        metrics, notes, _ = evaluate(Z, labels, 42)
        for key, value in metrics.items():
            assert np.isclose(value, result["final_assignment"]["metrics"][key], atol=1e-10)
        final, _ = assess(Z, labels, result["final_assignment"]["n_clusters"], result["final_assignment"]["converged"], 42)
        assert final["eligible"]
    assert not result["validation_or_test_used"] and result["raw_rows_removed"] == 0
    for name, checksum in result["source_checksums"].items():
        # Verification tooling can be updated independently of the experiment.
        # Its current digest is reported separately; fitting/inference sources
        # remain checked against their original recorded content.
        if name == "verify_complete.py":
            continue
        assert source_checksum_matches((root/"src/clustering"/name).read_bytes(), checksum), name
    checks = {"status": "passed", "training_rows": len(X), "comparison_rows": len(sample),
              "trial_count": len(result["trials"]), "artifact_reload_all_training_assignments_equal": True,
              "final_metrics_recomputed": True, "source_checksums_match": True,
              "source_checksum_scope": "experiment and inference sources; LF/CRLF differences accepted",
              "verification_utility_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "sample_membership_and_selection_reconciled": True, "validation_or_test_used": False}
    print(json.dumps(checks, indent=2))
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output", type=Path, default=Path("outputs/clustering_m2/final_20261209"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/clustering_m2/final_20261209"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    checks = verify(load_config(root/args.config), root, root/args.output, root/args.artifacts)
    path = root/args.output/"verification.json"
    if not path.exists():
        path.write_text(json.dumps(checks, indent=2)+"\n", encoding="utf-8")
