<div align="center">

# 🏨 City Hotel Booking

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Regression](https://img.shields.io/badge/Regression-2563EB)
![Classification](https://img.shields.io/badge/Classification-0F766E)
![Clustering](https://img.shields.io/badge/Clustering-7C3AED)

**Recorded rate estimation · Cancellation prediction · Booking groups**

</div>

## Project

A CSE382 project combining data analysis, reusable preprocessing, model
comparison and saved-model inference in a Streamlit application.

The project uses City Hotel H2 only: **79,330 bookings and 31 source variables**.

- Three baseline/tuned model families per supervised task, using grid search
  and five-fold group-aware training CV.
- Controlled PCA comparisons for Linear and Logistic Regression, plus LDA
  for Logistic Regression.
- K-Means, agglomerative and Gaussian mixture clustering, with parameter
  searches, stability checks and booking profiles.
- Immediate ADR and cancellation predictions from the original frozen
  pipelines, without retraining. M1 evidence is preserved.

## Selected Results

| Task / selected model | Evaluation population | Results |
| --- | --- | --- |
| Regression · tuned Random Forest | 11,899 held-out test bookings | MAE **11.5966** · RMSE **19.1787** · R² **0.7952** |
| Classification · tuned Random Forest | 11,899 held-out test bookings, threshold **0.20** | F1 **0.6567** · Recall **0.8880** · ROC-AUC **0.7237** |
| Clustering analysis · bounded Ward, k=3 | 5,000 training bookings; silhouette sampled on 3,000 | Silhouette **0.2416** · Davies–Bouldin **1.6187** |
| Clustering assignment · bounded K-Means, k=2 | 55,532 training bookings; sampled silhouette | Silhouette **0.2181** · Davies–Bouldin **2.0953** |

Full candidate comparisons remain in [saved results](outputs/README.md).
Supervised selection used development data; final fits used training only.
Hierarchy wins the clustering analysis, while a separate K-Means pipeline
supports new-booking assignment through the clustering command.

H2 is a later booking snapshot: booking-entry feature timing remains
provisional. Grouped random evaluation does not establish future-period
performance, and clusters are descriptive rather than validated business segments.

## Run the App

From the repository root, using **Python 3.13.6**:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m streamlit run app/dashboard.py
```

Open the Local URL printed in the terminal. Stop with **Ctrl+C**.

| Page | Contents |
| --- | --- |
| Overview | Dataset split and selected-model results |
| Data Analysis | Saved EDA figures and summary tables |
| Regression | Baseline/tuned comparisons, PCA, search settings and final test |
| Classification | Baseline/tuned comparisons, PCA/LDA, thresholds and final test |
| Clustering | Algorithm comparisons, visualizations and group profiles |
| Booking Prediction | Enter a booking to obtain ADR and cancellation estimates |

Viewing saved results needs neither raw H2 nor fitted model binaries.
Booking Prediction additionally requires these trusted local bundles:

| Directory | Required files |
| --- | --- |
| `outputs/regression_m2/` | `regression.joblib`, matching `freeze.json` and `forest_tuned_validation.json` |
| `outputs/classification_m2_youssef_20261206/` | `classification.joblib`, matching `freeze.json` and `forest_tuned_validation.json` |

Freeze records and validation evidence are included; restore the original
model binaries locally. Integrity failures are reported rather than bypassed.
Unknown Children remains distinct from zero; the classifier uses its frozen
threshold. See [application details](app/README.md).

## Data and Verification

For data checks or experiment reproduction, place the unchanged source at
`data/H2.csv`; see [data setup](data/README.md). Seed 42 gives frozen counts of
**55,532 training / 11,899 validation / 11,899 test** rows. Active input counts
are 16 for each supervised task and 11 for clustering.

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -B -m pytest tests -q -p no:cacheprovider
.\.venv\Scripts\python.exe -B main.py cluster view
```

Software tests and local saved-model checks serve different purposes.
See [shared evaluation](docs/member2_m2.md),
[clustering commands](docs/clustering_m2_guide.md) and
[experiment reports](reports/README.md) for details. Use fresh directories
for development reruns; never retune using final test scores.

## Repository Layout

| Location | Purpose |
| --- | --- |
| `app/` | Streamlit dashboard and university logos |
| `src/` | Data, feature policy, preprocessing, tuning and task implementations |
| `outputs/` | Frozen assignments, EDA, comparisons, metrics and figures |
| `reports/` · `docs/` | Technical evidence, decisions and usage guides |
| `tests/` · `scripts/` | Automated checks, reconciliation and plotting tools |
| `artifacts/` | Local clustering models and metadata; binaries excluded from Git |

Raw data, fitted models, environments, caches and submission packages stay
outside Git. Model artifacts remain available locally for the demonstration.
See [team contributions and workflow](CONTRIBUTING.md) for ownership and review.

[City-Hotel-Booking-ML on GitHub](https://github.com/City-Hotel-Booking/City-Hotel-Booking-ML)