# Results and Evaluation Evidence

Saved data checks, experiment comparisons, figures and evaluation records.

## Shared Data Evidence

| Location | Contents |
| --- | --- |
| `data/` | Source validation, schema, unusual-record review, frozen split and preparation checks |
| `eda/` | Descriptive tables, figures and their manifest |
| `evaluation_m2/` | Shared training-fold assignments and preprocessing verification |
| `verification.json` | Historical independent data-verification receipt |

Preserve source row IDs, source identity and frozen assignments.
EDA describes the dataset; it is not predictive model evaluation.

## Milestone 2 Results

| Location | Owner | Contents |
| --- | --- | --- |
| `regression_m2/` | Paula | Baseline/tuned comparisons, PCA, frozen selection, final test and reproduction receipt |
| `classification_m2_youssef_20261206/` | Youssef | Baseline/tuned comparisons, PCA/LDA, threshold selection, final test and inference checks |
| `clustering_m2/final_20261209/` | Aya | Final clustering comparison, selection, profiles, stability and figures |

CV and validation results are development evidence. Supervised final test
results are stored separately in each task's `final_test.json`.
Do not use final test scores for further model or threshold selection.

Clustering comparison-sample scores and full-training scores describe
different evaluation populations. Interpret them using the clustering report.

Earlier clustering investigations remain under the other dated
`clustering_m2/` subdirectories. They document development history and are
not additional final selections.

## Milestone 1 Results

| Location | Contents |
| --- | --- |
| `regression/` | Original regression baseline and additional fixed comparisons |
| `classification/` | Original cancellation baseline |
| `clustering/` | Original clustering baseline, profiles and preparation checks |

These records preserve the earlier experiments. Their timings, environments
and test counts describe their recorded runs.

## Local Models and Temporary Files

The trusted regression and classification pipelines are supplied locally
beside their matching task freeze records. Clustering artifacts belong under
`artifacts/clustering_m2/`.

Fitted model files are excluded from Git. Preserve their original bytes and
matching metadata when transferring them between machines.

Use ignored `outputs/tmp/` for scratch output. Keep raw H2 outside result
folders, at the configured data path.

## Maintaining Results

- Keep reported values consistent with the task reports.
- Preserve freeze records and the evidence referenced by their checksums.
- Use new output directories for development reruns.
- Do not manually replace historical metrics, timings or environment values.
- Explain unavailable metrics instead of substituting zero.
