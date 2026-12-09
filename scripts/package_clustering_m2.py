"""Build a local review ZIP: committed base plus only the clustering contribution.

Unrelated working-tree changes (including regression outputs) are not included.
This is not a submitted commit or a replacement for team review.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = ["main.py", "README.md", "tests/test_clustering.py", "tests/test_clustering_m2.py",
         "docs/clustering_m2_guide.md", "reports/clustering_m2.md", "examples/clustering_m2_bookings.csv",
         "src/clustering/kmeans_search.py", "src/clustering/kmeans_stability.py",
         "src/clustering/agglomerative_search.py", "src/clustering/representation.py",
         "src/clustering/complete.py", "src/clustering/verify_complete.py",
         "scripts/plot_clustering_m2.py", "scripts/package_clustering_m2.py",
         "scripts/check_clustering_submission.py", "reports/clustering_m2_submission_review.md"]


def allowed(name):
    path = Path(name)
    forbidden_parts = {".git", "venv", "env", ".venv", "__pycache__", ".pytest_cache", ".vscode", ".idea"}
    return not (set(path.parts) & forbidden_parts or name.startswith(("outputs/tmp/", "outputs/logs/", "submission/"))
                or name.startswith("artifacts/") and name != "artifacts/README.md"
                or path.name.startswith(".env") or path.name.lower()=="h2.csv"
                or path.suffix.lower() in {".joblib", ".pkl", ".pickle", ".pyc", ".onnx", ".h5", ".pt", ".pth"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("submission/aya_clustering_m2_review.zip"))
    args = parser.parse_args()
    destination = ROOT/args.output
    if destination.exists():
        raise FileExistsError("Choose a new ZIP path; existing bundles are preserved.")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    base_bytes = subprocess.check_output(["git", "archive", "--format=zip", "HEAD"], cwd=ROOT)
    files = {}
    with zipfile.ZipFile(io.BytesIO(base_bytes)) as base:
        for info in base.infolist():
            if not info.is_dir() and allowed(info.filename):
                files[info.filename] = base.read(info)
    overlay = list(FILES)
    overlay += [p.relative_to(ROOT).as_posix() for p in (ROOT/"outputs/clustering_m2").rglob("*") if p.is_file()]
    for name in overlay:
        if not allowed(name):
            raise ValueError(f"Excluded file in overlay: {name}")
        files[name] = (ROOT/name).read_bytes()
    provenance = {"repository": "https://github.com/City-Hotel-Booking/City-Hotel-Booking-ML",
                  "base_commit": revision, "submitted_commit": None,
                  "status": "local review snapshot: base commit plus uncommitted clustering changes; not a submitted Git revision",
                  "unrelated_working_tree_changes_included": False,
                  "excluded": ["H2 raw data", "fitted artifacts", "environments", "caches", "temporary files"],
                  "clustering_overlay_sha256": {name: hashlib.sha256(files[name]).hexdigest() for name in sorted(overlay)}}
    files["CLUSTERING_REVIEW_MANIFEST.json"] = json.dumps(provenance, indent=2).encode()
    files["CLUSTERING_REVIEW_README.txt"] = (
        "Local clustering review bundle, not a final team submission.\n"
        f"Base commit: {revision}\n"
        "Repository: https://github.com/City-Hotel-Booking/City-Hotel-Booking-ML\n"
        "Clustering modifications are uncommitted; no submitted commit SHA exists yet.\n"
        "Read docs/clustering_m2_guide.md and reports/clustering_m2.md.\n"
        "Supply the unchanged H2 locally and regenerate artifacts into new paths.\n"
        "Unrelated local regression changes were not included.\n"
        "Final team integration, review and actual submitted commit SHA remain team actions.\n"
    ).encode()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(files):
            archive.writestr(name, files[name])
    with zipfile.ZipFile(destination) as archive:
        assert archive.testzip() is None
        assert all(allowed(name) for name in archive.namelist())
        assert archive.read("main.py")== (ROOT/"main.py").read_bytes()
        assert archive.read("reports/clustering_m2.md") == (ROOT/"reports/clustering_m2.md").read_bytes()
    print(f"Created {destination}: {len(files)} files, {destination.stat().st_size:,} bytes; no fitted artifacts or raw H2.")


if __name__ == "__main__":
    main()
