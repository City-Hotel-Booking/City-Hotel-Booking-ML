# Project Reports

Technical reports, experiment results and evaluation policies for the
City Hotel Booking project.

## Milestone 2

| Report | Owner | Contents |
| --- | --- | --- |
| [Data review](data_review_m2.md) | Zeina | Training population, input semantics and booking-time limitations |
| [Development protocol](development_protocol_m2.md) | Michael | Group-aware CV, tuning, preprocessing and final-fit rules |
| [Leakage audit](leakage_audit_m2.md) | Michael | Shared safeguards and remaining evaluation limitations |
| [Shared evaluation handoff](handoff_member2_m2.md) | Michael | Interfaces and recorded preparation checks |
| [Regression](regression_m2.md) | Paula | Three baseline/tuned pairs, PCA, selected model and final test |
| [Classification](classification_m2_youssef.txt) | Youssef | Three baseline/tuned pairs, PCA/LDA, threshold selection and final test |
| [Classification handoff](handoff_member4_m2.txt) | Youssef | Saved-model loading, input contract and application integration |
| [Clustering](clustering_m2.md) | Aya | Three algorithm families, parameter searches, stability and assignment model |

Supervised final test results are recorded separately from development
comparisons. Clustering uses the documented training population and
unsupervised selection criteria.

The Streamlit application is implemented in app/dashboard.py and integrates
saved-result visualization with regression and classification inference.
Clustering assignment is available through the shared CLI.

Local verification of the integrated application has passed. The consolidated
final project report is available in Markdown, PDF and Word formats under
`final report/` at the repository root.

## Data and Experiment Decisions

| Report | Contents |
| --- | --- |
| [EDA](eda_notes.md) | Source summaries, descriptive tables and figures |
| [Unusual-record review](data_review.md) | Missing values, duplicates, unusual records and overlapping flags |
| [Source compatibility](member1_integration.md) | Source identity, normalization and shared data interfaces |
| [Decision tracker](decisions.md) | Implemented policies, provisional assumptions and unresolved decisions |

## Milestone 1 Evidence

The original task reports remain available for comparison:

- [Regression baseline](regression_m1.md)
- [Additional fixed regression comparisons](regression_enhancement_m1.md)
- [Classification baseline](classification_m1.md)
- [Clustering baseline](clustering_m1.md)
- [Preliminary leakage audit](leakage_audit_m1.md)

The original integrated Milestone 1 report is retained separately as a
local archive. The individual Milestone 1 task reports remain available
in this directory.

## Maintaining Evidence

Reported values must match the saved results under `outputs/`.
Historical test counts and environments describe their recorded runs.

`main.py analyze` regenerates `eda_notes.md` and `data_review.md`.
Changes to their generated wording must also be reflected in the
corresponding generator.

Retain documented scientific limitations. A merged implementation or
passing test suite does not establish booking-time feature availability.
