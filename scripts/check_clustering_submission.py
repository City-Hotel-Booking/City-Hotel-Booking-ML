"""Read-only preflight and exact path list for Aya's M2 contribution.

This checks the whole working diff, not only the already filtered review ZIP.
It never stages, commits, merges, deletes or pushes files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from package_clustering_m2 import FILES, allowed


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def audit():
    base = git("rev-parse", "origin/main")
    branch = git("branch", "--show-current")
    changed = set(git("diff", "--name-only", "origin/main").splitlines())
    changed.update(git("ls-files", "--others", "--exclude-standard").splitlines())
    changed.discard("")
    owned = lambda p: p in FILES or p.startswith("outputs/clustering_m2/")
    paths = sorted(p for p in changed if owned(p) and allowed(p))
    unrelated = sorted(p for p in changed if not owned(p))
    staged = git("diff", "--cached", "--name-only").splitlines()
    staged_unrelated = [p for p in staged if p and not owned(p)]
    source = ROOT/"data/H2.csv"
    checksum = hashlib.sha256(source.read_bytes()).hexdigest()
    expected = "6796f5b9b2b9e7281662b29730fc2880f8e614107d0d14d09be2ede1a6e605a4"
    if checksum != expected:
        raise ValueError("H2 differs from the frozen City Hotel source.")
    if staged_unrelated:
        raise ValueError(f"Unrelated staged changes: {staged_unrelated}")
    if any(not allowed(p) for p in paths):
        raise ValueError("Raw data, artifacts or local environment in proposed paths.")
    return {"base_origin_main": base, "branch": branch,
            "branch_contains_origin_main": subprocess.run(["git", "merge-base", "--is-ancestor", "origin/main", "HEAD"], cwd=ROOT, capture_output=True).returncode==0,
            "raw_source_checksum_matches": True, "clustering_paths": paths,
            "unrelated_working_changes_not_for_this_submission": unrelated,
            "unrelated_staged_changes": staged_unrelated,
            "warning": "Stage only the listed clustering paths. Do not use git add . when unrelated working changes exist.",
            "scientific_review": "Shared snapshot timing and outcome-stratified population limitations remain documented; no team approval claimed."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="New JSON audit file; also writes a sibling .paths.txt file.")
    args = parser.parse_args()
    result = audit()
    if args.write:
        path = ROOT/args.write
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
        with path.with_suffix(".paths.txt").open("x", encoding="utf-8", newline="\n") as stream:
            stream.write("\n".join(result["clustering_paths"])+"\n")
    print(json.dumps({key: value for key, value in result.items() if key != "clustering_paths"}, indent=2))
    print(f"Clustering files selected for review: {len(result['clustering_paths'])}")
