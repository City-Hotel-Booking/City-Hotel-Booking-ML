# Local Inference Artifacts

Clustering models and fitted visualization objects are stored locally
under `artifacts/clustering_m2/`.

The supervised application loads its original frozen pipelines from:

- `outputs/regression_m2/regression.joblib`
- `outputs/classification_m2_youssef_20261206/classification.joblib`

Keep each model with its matching freeze record and validation evidence.
Preserve original file bytes and recorded checksums.

Fitted artifacts are excluded from Git and the submission ZIP.
They must remain available locally for inference and the discussion.

