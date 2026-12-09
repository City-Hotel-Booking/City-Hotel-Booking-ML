# Milestone 2 clustering: run and demonstrate

This guide covers Aya's K-Means, agglomerative and GMM experiments, comparison
results, and saved-model booking assignment.

## Setup

Open the repository root in VS Code. Select Python 3.13.6 from
`venv/aya-m2/Scripts/python.exe`. Install the unchanged shared requirements in
your own environment if necessary:

```powershell
.\venv\aya-m2\Scripts\python.exe -m pip install -r requirements-dev.txt
```

Keep the unchanged City Hotel `H2.csv` at `data/H2.csv`; it is not packaged.
Keep the existing frozen manifest and config. Do not rerun `prepare` to change
the split. The code verifies source identity through the shared loader.

## View existing results without training

```powershell
.\venv\aya-m2\Scripts\python.exe -B main.py cluster view
```

Open `outputs/clustering_m2/final_20261209/comparison.csv` for baseline/optimized
rows and `results.json` for all trials, rejected candidates, warnings and
selection details. Blank metrics have an explanation in the JSON; they are
not zero. Read `reports/clustering_m2.md` for interpretation and limitations.

## Regenerate experiments and local artifacts

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:MPLCONFIGDIR = "$PWD\outputs\tmp\matplotlib"
.\venv\aya-m2\Scripts\python.exe -B main.py cluster run
```

An existing output or artifact directory is rejected to preserve earlier
evidence. On another machine the default artifacts must be regenerated, but
packaged result evidence already exists. Use new paths for a complete rerun:

```powershell
.\venv\aya-m2\Scripts\python.exe -B main.py cluster run --output outputs/clustering_m2/reproduction --artifacts artifacts/clustering_m2/reproduction
.\venv\aya-m2\Scripts\python.exe -B main.py cluster view --output outputs/clustering_m2/reproduction
```

The run evaluates 84 settings: 42 per representation. Parameters and selection
rules are saved in `protocol.json` before new scores are computed. Each
algorithm has a fixed K=3 baseline. The optimized candidate must pass the
declared convergence and cluster-size checks. Some original-representation
searches may have no eligible solution; those are reported explicitly.

The shared preprocessor learns from all 55,532 frozen training bookings only.
Models are compared on the same fixed uniform sample of 5,000 training rows;
silhouette uses the same 3,000 sample rows, DB uses all 5,000. Native optimized
models in the chosen assignment representation are then fitted on all training
rows and scored separately. Sample and full-population metrics are not pooled.

`shared` preserves the M1 distance representation. `bounded3` is a separate
clustering-only sensitivity representation: standardized numeric outputs are
limited to [-3, 3], while one-hot category columns remain unchanged. It keeps
every booking and leaves raw data, shared builders and M1 evidence unchanged.
The limit is a declared setting, not a measured truth about valid party sizes.
Scores in different representations describe different geometries.

## Assign new bookings without retraining

```powershell
.\venv\aya-m2\Scripts\python.exe -B main.py cluster predict --input examples/clustering_m2_bookings.csv --output outputs/tmp/clustering_assignments.csv
Get-Content outputs/tmp/clustering_assignments.csv
```

Choose a new output filename on repeat runs. For regenerated artifacts, add
`--artifacts artifacts/clustering_m2/reproduction`. Input must have exactly the
11 saved feature columns. Extra outcomes and IDs, negative/fractional counts,
invalid months and nonbinary returning-guest flags are rejected. Missing
Children is allowed; unknown categories are handled by the saved encoder.

Field rules reuse Zeina's validator functions because her public dispatcher
currently supports regression and classification only.

The pipeline checksum is verified before loading. Only load artifacts produced
locally or from a trusted source: joblib is a Python serialization format.
Inference loads the saved preprocessing, optional bound and native model;
it never refits. Cluster IDs are arbitrary and can change after regeneration.
Hierarchy has no native `predict`; the assignment model is selected separately
if hierarchy wins the analysis comparison.

## Verify

```powershell
.\venv\aya-m2\Scripts\python.exe -B -m src.clustering.verify_complete
.\venv\aya-m2\Scripts\python.exe -B -m pytest -q -p no:cacheprovider
```

The verifier checks source identity, sample membership, the 84-setting search, eligible
selection, profile totals, source-code hashes, artifact reload and every saved
training assignment. It recomputes final internal metrics.
Source checks accept Git's LF/CRLF conversion but still reject code changes.
The verification utility's own digest is reported separately from the original
experiment-source digests.

For a reproduction, give it matching `--output` and `--artifacts` paths.
To create comparison PCA panels for that new run, use:

```powershell
.\venv\aya-m2\Scripts\python.exe -B scripts/plot_clustering_m2.py --output outputs/clustering_m2/reproduction --artifacts artifacts/clustering_m2/reproduction
```

The plotting command refits the selected settings and checks their scores
against the saved results. It refuses to overwrite existing figures.

## Application integration

The shared `main.py` exposes `cluster run`, `cluster view` and `cluster predict`.
Existing commands are retained. Makarious can call the same Python functions
in `src.clustering.complete`; avoid duplicating training or inference logic.
`view` loads evidence without H2 or fitted artifacts. `predict` needs only input,
the saved artifact/metadata and installed project code; `run` needs H2 and the
frozen split. Only clustering routes were added to the shared application.

Makarious handles the combined application and final team submission.

## Source and artifacts for submission

Repository: https://github.com/City-Hotel-Booking/City-Hotel-Booking-ML

Keep `artifacts/clustering_m2/` locally for the discussion, including
`assignment_pipeline.joblib`, `visualization_pca.joblib`, metadata and training
assignments. Exclude fitted artifacts, H2, environments, caches and temporary
files from Git and the submitted ZIP. Use `scripts/package_clustering_m2.py`
to prepare a review bundle. Its manifest records the base commit and
uncommitted clustering changes. Add the actual submitted commit SHA after
the team review and commit.

```powershell
.\venv\aya-m2\Scripts\python.exe -B scripts/package_clustering_m2.py
```

The package combines committed HEAD with the listed clustering changes.
Unrelated uncommitted regression changes stay outside the package.
`CLUSTERING_REVIEW_MANIFEST.json` records the base revision and clustering
file checksums.

Before preparing a PR, read the [submission review](../reports/clustering_m2_submission_review.md).
Run `scripts/check_clustering_submission.py` to check the diff against
`origin/main` and obtain an exact list of clustering files. Avoid `git add .`
when unrelated working changes are present.
