<h1 align="center">🏨 City Hotel Booking</h1>

**Ain Shams University — Faculty of Engineering**

**CSE382 — Introduction to Machine Learning**

**Repository:** [City-Hotel-Booking-ML](https://github.com/City-Hotel-Booking/City-Hotel-Booking-ML)

| Team member | ID |
| --- | --- |
| Michael Hany Shawky Habib Awad | 23P0409 |
| Paula Adel Harby Makari Bakheet | 23P0405 |
| Youssef Gerges Ayad Klob | 23p0413 |
| Makarious Safa Malky Attia | 2300607 |
| Zeina Hany Saber Abdelghaffar Abdelmoneim | 23p0076 |
| Aya Allah Mohamed Mahmoud Hassan | 2200627 |


---

## Table of Contents

1. [Abstract](#sec-1)
2. [Introduction and Project Objectives](#sec-2)
3. [Dataset and Exploratory Data Analysis](#sec-3)
   - [Source identity and variable groups](#sec-3-1)
   - [Data quality, missing values, and duplicates](#sec-3-2)
   - [EDA results and figures](#sec-3-3)
4. [Shared Preparation and Experimental Methodology](#sec-4)
   - [Prediction point and feature policy](#sec-4-1)
   - [Frozen split and duplicate groups](#sec-4-2)
   - [Preprocessing and dimensionality reduction](#sec-4-3)
   - [Model selection and evaluation protocol](#sec-4-4)
5. [Regression: Recorded ADR Estimation](#sec-5)
   - [Objective, inputs, and metrics](#sec-5-1)
   - [Baseline and fixed-configuration comparisons](#sec-5-2)
   - [Algorithms and hyperparameter tuning](#sec-5-3)
   - [PCA and extreme-value analysis](#sec-5-4)
   - [Frozen model, final test, and inference](#sec-5-5)
6. [Classification: Booking Cancellation](#sec-6)
   - [Objective, inputs, and metrics](#sec-6-1)
   - [Initial baseline](#sec-6-2)
   - [Algorithms and hyperparameter tuning](#sec-6-3)
   - [Original, PCA, and LDA comparison](#sec-6-4)
   - [Threshold selection and validation evidence](#sec-6-5)
   - [Final test and saved inference](#sec-6-6)
7. [Clustering: Booking Groups and Assignment](#sec-7)
   - [Purpose and initial baseline](#sec-7-1)
   - [Representations and search protocol](#sec-7-2)
   - [Baseline and optimized results](#sec-7-3)
   - [Stability and hierarchy interpretation](#sec-7-4)
   - [Full-training assignment pipeline](#sec-7-5)
   - [Visualizations and earlier investigations](#sec-7-6)
8. [Integrated Application and System Architecture](#sec-8)
   - [System architecture](#sec-8-1)
   - [Navigation and Overview](#sec-8-2)
   - [Data Analysis and model comparison pages](#sec-8-3)
   - [Booking input and saved-pipeline inference](#sec-8-4)
   - [Demonstrated booking and prediction results](#sec-8-5)
   - [Model integrity and reliable result handling](#sec-8-6)
9. [Final Leakage Audit and Scientific Limitations](#sec-9)
10. [Overall Results and Discussion](#sec-10)
11. [Team Contributions](#sec-11)
12. [Conclusion](#sec-12)
13. [References](#sec-13)

[Browse the List of Figures](#list-of-figures)


<a id="list-of-figures"></a>
## List of Figures

<details>
<summary>Expand the 35-figure index</summary>

- [Figure 1. Full-source cancellation balance; descriptive counts, not model predictions.](#fig-1)
- [Figure 2. Saved ADR distribution. Extreme recorded values remain in the experimental population.](#fig-2)
- [Figure 3. Source missingness/not-applicable evidence; interpret the two categories separately.](#fig-3)
- [Figure 4. Lead-time and stay-length distributions. This descriptive use of stay fields does not make them active model inputs.](#fig-4)
- [Figure 5. Monthly arrivals across the observed source period; 2015 and 2017 are partial years.](#fig-5)
- [Figure 6. Observed cancellation proportions by market segment; small groups require caution.](#fig-6)
- [Figure 7. Recorded ADR by reserved room code. Codes are source categories, not inferred room descriptions.](#fig-7)
- [Figure 8. Baseline linear-model residual diagnostics on validation.](#fig-8)
- [Figure 9. Initial fixed-configuration regression comparison; distinct from the systematic tuning study.](#fig-9)
- [Figure 10. Fixed-configuration Histogram Gradient Boosting validation residual diagnostics.](#fig-10)
- [Figure 11. Fixed-configuration regularized Random Forest validation residual diagnostics.](#fig-11)
- [Figure 12. Regression training-CV and validation MAE comparison; lower is better.](#fig-12)
- [Figure 13. Baseline Logistic Regression validation confusion matrix at threshold 0.50.](#fig-13)
- [Figure 14. Classification development comparison: CV F1, validation F1 at 0.50, and validation F1 at each selected threshold.](#fig-14)
- [Figure 15. Validation ROC curves for the declared development candidates; not final-test curves.](#fig-15)
- [Figure 16. Validation precision-recall curves for the declared development candidates; average precision is reported separately.](#fig-16)
- [Figure 17. Frozen Random Forest final-test confusion matrix at threshold 0.20.](#fig-17)
- [Figure 18. Saved validation/final-test comparison for the frozen classifier. Similarity across these random subsets does not establish future-period generalization.](#fig-18)
- [Figure 19. Baseline K-Means cluster sizes on the full training population.](#fig-19)
- [Figure 20. Baseline training-fitted PCA display; a 2D projection does not preserve all clustering distances.](#fig-20)
- [Figure 21. Saved bounded-representation internal-metric comparison.](#fig-21)
- [Figure 22. Saved shared-representation metric comparison; high scores must be interpreted with eligibility and stability.](#fig-22)
- [Figure 23. All bounded baseline/optimized clustering slots displayed in shared comparison-sample PCA coordinates. PCA is for visualization only.](#fig-23)
- [Figure 24. Bounded Ward hierarchy on the comparison sample, displaying the last 30 branches.](#fig-24)
- [Figure 25. Final full-training K-Means assignment visualization and sizes. The PCA display fits 55,532 rows and shows a reproducible 10,000-row sample.](#fig-25)
- [Figure 26. Earlier full-training K-Means K investigation; historical development evidence rather than the final model-selection experiment.](#fig-26)
- [Figure 27. Earlier unbounded hierarchical comparison, retained to document the development investigation.](#fig-27)
- [Figure 28. Final shared-representation comparison panels, documenting the sensitivity that motivated the bounded interpretation.](#fig-28)
- [Figure 29. Application Overview with frozen split counts and the selected regression, classification, and clustering summaries.](#fig-29)
- [Figure 30. Data Analysis page showing the saved source cancellation-balance visualization.](#fig-30)
- [Figure 31. Regression page with Model Comparison and Final Test tabs and the baseline-versus-tuned comparison view.](#fig-31)
- [Figure 32. Classification page with experiment selectors and the development F1 comparison; this is distinct from the frozen final-test evaluation.](#fig-32)
- [Figure 33. Clustering page identifying the three-group hierarchy analysis and separate two-group assignment model, with the bounded algorithm-comparison view.](#fig-33)
- [Figure 34. Complete booking-input form, including separate unknown-Children status and the Predict Booking submission control.](#fig-34)
- [Figure 35. Actual submitted-booking result: predicted ADR 115.47 and cancellation probability 12.2%, classified as Not canceled at the frozen 0.20 threshold.](#fig-35)

</details>

<a id="sec-1"></a>
## 1. Abstract

This project integrates recorded Average Daily Rate (ADR) regression, cancellation classification, and booking clustering using the unchanged City Hotel H2 dataset of 79,330 bookings and 31 variables. It combines source validation, exploratory analysis, task-specific preprocessing, five-fold group-aware supervised evaluation, and comparisons of three model families per task, including tuning and controlled PCA/LDA studies.

With frozen training-only fits, the selected Random Forest regressor achieves test MAE 11.5966, RMSE 19.1787, and R² 0.7952. The Random Forest classifier, at a validation-selected threshold of 0.20, achieves test F1 0.6567, recall 0.8880, and ROC-AUC 0.7237. Across 84 clustering configurations, bounded Ward clustering with three groups wins the declared analysis comparison (silhouette 0.2416; Davies–Bouldin 1.6187); a separate two-group K-Means pipeline supports new-booking assignment.

A six-page Streamlit application displays saved evidence and generates fresh ADR and cancellation estimates without retraining. Results describe the source snapshot under a grouped random split; future-period performance and original booking-entry feature availability are not established.

<a id="sec-2"></a>
## 2. Introduction and Project Objectives

Hotel booking analysis involves three complementary tasks: estimating recorded rates, predicting cancellations, and identifying similar booking groups.

| Task | Objective | Output | Evaluation |
| --- | --- | --- | --- |
| Regression | Estimate recorded ADR | Continuous rate estimate | MAE, RMSE, R² |
| Classification | Predict cancellation | Class-1 probability and thresholded label | Accuracy, precision, recall, F1, ROC-AUC, average precision |
| Clustering | Describe booking similarities | Analysis groups and reusable assignment labels | Silhouette, Davies–Bouldin, stability, profiles |

The project connects validated data and reusable preprocessing with fair model comparisons, dimensionality-reduction studies, leakage controls, frozen evaluation, and a local web application. Each component builds on the team's existing implementations and saved evidence to form one reproducible system.

<a id="sec-3"></a>
## 3. Dataset and Exploratory Data Analysis

<a id="sec-3-1"></a>
### 3.1 Source Identity and Variable Groups

Only the City Hotel source, `H2.csv`, is used. Resort Hotel data are outside this project's population.

| Property | Value |
| --- | --- |
| Bookings | 79,330 |
| Original variables | 31 |
| Arrival period | 1 July 2015–31 August 2017 |
| Local source path | `data/H2.csv` |
| Source ordering | Preserved |
| Record identifier | Zero-based source position, `row_id`; metadata rather than an input feature |
| Raw-source modification | None |

Source SHA-256:

```text
6796f5b9b2b9e7281662b29730fc2880f8e614107d0d14d09be2ede1a6e605a4
```

The source combines numerical counts, categorical codes, dates, history indicators, and outcomes. The following grouping covers all 31 variables; it describes the schema rather than claiming that every field is an eligible model input.

| Variable group | Source columns |
| --- | --- |
| Outcomes and recorded rate | `IsCanceled`, `ADR`, `ReservationStatus`, `ReservationStatusDate` |
| Timing and stay | `LeadTime`, `ArrivalDateYear`, `ArrivalDateMonth`, `ArrivalDateWeekNumber`, `ArrivalDateDayOfMonth`, `StaysInWeekendNights`, `StaysInWeekNights` |
| Party composition | `Adults`, `Children`, `Babies` |
| Product and requests | `Meal`, `ReservedRoomType`, `AssignedRoomType`, `RequiredCarParkingSpaces`, `TotalOfSpecialRequests` |
| Commercial context | `Country`, `MarketSegment`, `DistributionChannel`, `DepositType`, `Agent`, `Company`, `CustomerType` |
| History and changes | `IsRepeatedGuest`, `PreviousCancellations`, `PreviousBookingsNotCanceled`, `BookingChanges`, `DaysInWaitingList` |

Evidence: [schema](../outputs/data/schema.csv), [source validation](../outputs/data/validation.json), and [EDA notes](../reports/eda_notes.md).

<a id="sec-3-2"></a>
### 3.2 Data Quality, Missing Values, and Duplicates

Validation reports zero blocking issues while retaining descriptive findings. The deterministic analysis/modeling view trims outer whitespace and recognizes documented missing tokens. Raw bytes remain unchanged. Unknown values and not-applicable categories have different meanings.

| Finding | Full-source count | Implemented interpretation |
| --- | ---: | --- |
| Unknown `Children` | 4 | Unknown count, not established zero; training-fitted median imputation when used |
| Unknown `Country` | 24 | Recorded missingness; Country is outside the active model features |
| `Agent = NULL` | 8,131 | Not applicable rather than a missing numerical identifier |
| `Company = NULL` | 75,641 | Not applicable rather than a missing numerical identifier |
| Excess exact duplicate rows | 25,902 | Rows preserved; duplicate groups kept within a split |
| Repeated normalized groups | 5,846 | Exact-match split metadata; no customer-identity claim |
| Records belonging to duplicate groups | 31,748 | Includes the first record of each repeated group |
| Zero recorded ADR | 1,208 | Retained |
| Zero total nights | 331 | Retained and flagged for interpretation |
| Zero total guests with complete guest counts | 167 | Retained and flagged |
| Zero adults | 390 | Review finding, not automatic invalidity |
| Recorded babies above two | 2 | Review flag; does not establish an erroneous observation |

The flags overlap. For example, all 331 zero-night source bookings have zero recorded ADR, so summing flag counts would double-count bookings. No score-driven deletion, deduplication, or target clipping is used. The regression learning population retains every finite ADR; all 55,532 training ADR values are finite.

Training-only review finds 785 zero-ADR bookings, 224 zero-night bookings, 100 complete zero-guest bookings, and 23,172 cancellations. The union of the first three flags contains 803 training bookings. These counts explain the population decision; they are not additional exclusions.

The source week number is retained rather than silently recomputed using ISO weeks. In the training review, 29,146 source week values differ from ISO numbering, while the observed source convention matches Sunday-start weeks with 1 January in week 1. The application requests the source/PMS week separately instead of claiming a universal calendar mapping.

Evidence: [missingness and cardinality](../outputs/eda/tables/missingness_and_cardinality.csv), [review flags](../outputs/eda/tables/review_flag_summary.csv), [flag overlaps](../outputs/eda/tables/review_flag_overlaps.csv), and [training review](../outputs/data/m2_training_review.json).

<a id="sec-3-3"></a>
### 3.3 EDA Results and Figures

EDA describes the full source. Its summaries are not predictive validation or test results, and source-wide percentiles are not fitted preprocessing rules.

#### 3.3.1 Cancellation balance

There are 46,228 noncanceled bookings and 33,102 canceled bookings: approximately 58.27% and 41.73%, respectively. Accuracy alone is insufficient because a model predicting no cancellations can already obtain approximately 58.27% accuracy on similarly balanced subsets. Positive-class recall and F1 are therefore central to the classification analysis.

<a id="fig-1"></a>

![Figure 1. Full-source cancellation balance; descriptive counts, not model predictions.](figures/figure_01_cancellation_balance.png)

*Figure 1. Full-source cancellation balance; descriptive counts, not model predictions.*

#### 3.3.2 ADR distribution and unusual rates

Recorded ADR has median 99.90, mean approximately 105.30, minimum zero, and maximum 5,400. The upper tail is highly skewed. The descriptive 1.5-IQR interval [9.0, 196.2] flags 3,377 bookings for review; these are not automatically errors. The distribution figure includes views intended to make the typical range and tail interpretable. Any display zoom or hidden fliers changes only the plot, not the retained regression population.

<a id="fig-2"></a>

![Figure 2. Saved ADR distribution. Extreme recorded values remain in the experimental population.](figures/figure_02_adr_distribution.png)

*Figure 2. Saved ADR distribution. Extreme recorded values remain in the experimental population.*

#### 3.3.3 Missingness, planning horizon, and stay length

Unknown Children values are rare but semantically important. Agent and Company NULL values describe not-applicable categories, so their frequency must not be presented as ordinary missing-value rates. LeadTime has median 74 days and skewness approximately 1.39, motivating the implemented `log1p` transformation for scaled linear/distance representations. Stay-length summaries are descriptive; the active feature policy does not use the two recorded night-count fields.

<a id="fig-3"></a>

![Figure 3. Source missingness/not-applicable evidence; interpret the two categories separately.](figures/figure_03_missing_values.png)

*Figure 3. Source missingness/not-applicable evidence; interpret the two categories separately.*

<a id="fig-4"></a>

![Figure 4. Lead-time and stay-length distributions. This descriptive use of stay fields does not make them active model inputs.](figures/figure_04_lead_time_and_stay_length.png)

*Figure 4. Lead-time and stay-length distributions. This descriptive use of stay fields does not make them active model inputs.*

#### 3.3.4 Seasonal and categorical patterns

The first and last source years are incomplete. Monthly arrival plots can describe the observed period, but annual totals cannot be compared as if all years contain twelve months. Market-segment cancellation proportions and room-type ADR distributions describe associations; they do not establish causation or booking-entry availability.

<a id="fig-5"></a>

![Figure 5. Monthly arrivals across the observed source period; 2015 and 2017 are partial years.](figures/figure_05_arrivals_by_month.png)

*Figure 5. Monthly arrivals across the observed source period; 2015 and 2017 are partial years.*

| Market segment | Bookings | Cancellation fraction | Median recorded ADR |
| --- | --- | --- | --- |
| Online TA | 38,748 | 0.3740 | 114.00 |
| Offline TA/TO | 16,747 | 0.4283 | 90.00 |
| Groups | 13,975 | 0.6886 | 75.00 |
| Direct | 6,093 | 0.1733 | 111.25 |
| Corporate | 2,986 | 0.2147 | 79.00 |
| Complementary | 542 | 0.1181 | 0.00 |
| Aviation | 237 | 0.2194 | 95.00 |
| Undefined | 2 | 1.0000 | 15.00 |

Source: [market-segment summary](../outputs/eda/tables/market_segment_summary.csv). The Undefined segment contains only two bookings and cannot support a stable segment-level conclusion.

<a id="fig-6"></a>

![Figure 6. Observed cancellation proportions by market segment; small groups require caution.](figures/figure_06_cancellation_by_market_segment.png)

*Figure 6. Observed cancellation proportions by market segment; small groups require caution.*

<a id="fig-7"></a>

![Figure 7. Recorded ADR by reserved room code. Codes are source categories, not inferred room descriptions.](figures/figure_07_adr_by_reserved_room.png)

*Figure 7. Recorded ADR by reserved room code. Codes are source categories, not inferred room descriptions.*

<a id="sec-4"></a>
## 4. Shared Preparation and Experimental Methodology

<a id="sec-4-1"></a>
### 4.1 Prediction Point and Feature Policy

The implemented prediction point is initial booking entry into the Property Management System (PMS). Live inputs should contain values known at that point and history known before the current booking. H2 is a later booking snapshot, however, and it does not independently establish the initial timing of every recorded value. Experimental results must therefore be read as snapshot performance under this stated feature-availability assumption.

The active policy identifier remains `m1-draft-1` to preserve compatibility with frozen results and artifacts. The identifier is a version string; the final report describes the actual implemented feature lists without changing it.

| Input group | Regression | Classification | Clustering |
| --- | --- | --- | --- |
| LeadTime | Used | Used | Used |
| ArrivalDateMonth | Used | Used | Used |
| ArrivalDateYear, ArrivalDateWeekNumber, ArrivalDateDayOfMonth | Used | Used | Omitted to avoid additional calendar weighting/cohorts |
| Adults, Children, Babies | Used | Used | Used |
| Meal | Used | Used | Used |
| MarketSegment, DistributionChannel | Used | Used | Used |
| IsRepeatedGuest | Used | Used | Used |
| PreviousCancellations, PreviousBookingsNotCanceled | Used | Used | Omitted from the selected segmentation objective |
| ReservedRoomType, CustomerType | Used | Used | Used |
| Total active source features | **16** | **16** | **11** |

Both supervised tasks use this exact ordered list:

```text
LeadTime, ArrivalDateYear, ArrivalDateMonth, ArrivalDateWeekNumber,
ArrivalDateDayOfMonth, Adults, Children, Babies, Meal, MarketSegment,
DistributionChannel, IsRepeatedGuest, PreviousCancellations,
PreviousBookingsNotCanceled, ReservedRoomType, CustomerType
```

Clustering uses the same list after removing arrival year/week/day and the two previous-booking counts.

Targets, final status, final-status date, later room assignment, accumulated booking changes, and waiting duration are absent from the active input tables. Country, Agent, Company, DepositType, recorded night counts, parking requests, and special-request counts are also outside the selected feature lists. This conservatively avoids disputed timing, high-cardinality identities, and unestablished lifecycle semantics. Recorded ADR is not used to predict cancellation or define clusters; IsCanceled is not an ADR-regression input.

Evidence: [feature policy](../src/features/policy.py), [configuration](../config.yaml), and [Training data review](../reports/data_review_m2.md).

<a id="sec-4-2"></a>
### 4.2 Frozen Split and Duplicate Groups

The split is `m1-group-stratified-v1`, with seed 42 and approximate proportions 70%/15%/15%. Exact normalized duplicates remain in one outer subset. Groups are shuffled within cancellation class, processed with a size-aware allocation rule, and placed according to remaining split quotas; the saved manifest is the authoritative row assignment.

| Subset | Bookings | Not canceled | Canceled | Purpose |
| --- | ---: | ---: | ---: | --- |
| Training | 55,532 | 32,360 | 23,172 | Learned preprocessing, group-aware CV, and final training-only fits |
| Validation | 11,899 | 6,934 | 4,965 | Limited candidate/representation and classifier-threshold selection |
| Test | 11,899 | 6,934 | 4,965 | Final frozen supervised evaluation |
| Total | 79,330 | 46,228 | 33,102 | Original source population |

The duplicate hash covers all 31 normalized source fields, including outcomes. It is splitting metadata, not a learned input. This prevents identical full records from crossing splits but cannot establish independence of all related bookings or identify records with identical predictors and different outcomes. The same grouping rule is reused for training CV, aligned by source row ID. The random grouped design does not measure chronological generalization.

Clustering inherits these training rows. Although its model fitting and selection use no outcome columns, its population membership is outcome-informed by the original stratified/grouped split. No additional outcome filter or cancellation-based cluster optimization is applied.

Evidence: [manifest](../outputs/data/split_manifest.csv), [metadata](../outputs/data/split_metadata.json), and [group-fold implementation](../src/tuning/folds.py).

<a id="sec-4-3"></a>
### 4.3 Preprocessing and Dimensionality Reduction

All fitted transformations belong to the model pipeline. During supervised CV they are learned independently inside each training fold. Validation/test rows only undergo the already fitted transforms.

| Stage | Linear and distance models | Tree models |
| --- | --- | --- |
| Deterministic parsing | Trim/normalize documented tokens and parse numeric values | Same |
| Numeric missingness | Training-median imputation | Training-median imputation |
| LeadTime transformation | `log1p(LeadTime)` | Original numerical units |
| Numeric scaling | StandardScaler | No standard scaling |
| Categorical missingness | Constant missing marker | Same |
| Categorical representation | One-hot encoding; unseen categories ignored | Same |
| Schema control | Active ordered feature list; extra/outcome fields rejected at inference | Same |

The high-cardinality rare-category encoder is available in the shared builder but is dormant for the selected features because Country, Agent, and Company are excluded. No target encoding, synthetic oversampling, or probability calibration is reported as implemented. Class weighting is evaluated through classifier search spaces.

After full-training fitting, the selected supervised input representation contains 50 prepared features. Clustering produces 45 prepared features from its 11 source inputs. These are encoded dimensions, not extra original source variables. Fold-specific dimensions can differ when categorical levels differ.

PCA uses training-fitted full SVD and a declared 95%-variance rule. Binary classification LDA uses the SVD solver and at most one discriminant component, fitted using training-fold labels only. The shared densification guard checks a default float64 matrix budget of 256 MiB; this is not a bound on whole-process memory.

Clustering has a separate bounded numeric representation, explained in Section 7. It does not change the supervised preprocessor or raw source.

Evidence: [builders](../src/preprocessing/builders.py), [representation pipelines](../src/preprocessing/representations.py), and [shared development checks](../outputs/evaluation_m2/verification.json).

<a id="sec-4-4"></a>
### 4.4 Model Selection and Evaluation Protocol

The supervised development protocol is `m2-group-cv-v1`.

| Property | Regression | Classification |
| --- | --- | --- |
| Training folds | Five shuffled GroupKFold folds | Five shuffled StratifiedGroupKFold folds |
| Seed | 42 | 42 |
| Hyperparameter objective | Mean negative MAE, reported as positive MAE | Mean positive-class F1 using estimator predict |
| Development selection | Minimum validation MAE among declared candidates | Maximum validation F1 across declared candidates and thresholds |
| Final-fit population | Eligible training only | Training only |
| Final evaluation | Frozen test subset | Frozen test subset at frozen threshold |

CV scores are arithmetic means of fold scores, not pooled out-of-fold metrics. Group sizes may make fold row counts unequal. Within a task, candidates share the same folds. The two tasks use different fold strategies and need not have identical fold assignments.

The implemented model-owner searches are exhaustive grids. Baselines are one fixed setting; tuned families evaluate at least two distinct configurations. Search records retain the full space, selected parameters, fold scores, fingerprint, environment, and timings. Default search execution uses one worker and controlled numerical threads. Hidden estimator holdouts, incompatible internal CV, and unreviewed calibration are guarded against; Histogram Gradient Boosting disables early stopping.

The best pipeline from each search is refitted on training only. Validation compares those declared candidates. The selected model is saved and frozen before final supervised test evaluation. No train-plus-validation refit is used for the reported final models. Final test scores are not used to choose model settings or the classifier threshold.

Validation is still reused for selection, so its winning score may be optimistic. Search CV scores are also selection estimates rather than independent assessments of the final model. Timing records distinguish the selected pipeline's refit time from the full search time, which includes CV and refitting.

Evidence: [development protocol](../reports/development_protocol_m2.md), [search implementation](../src/tuning/search.py), and [fold manifest](../outputs/evaluation_m2/fold_manifest.csv).

<a id="sec-5"></a>
## 5. Regression: Recorded ADR Estimation

<a id="sec-5-1"></a>
### 5.1 Objective, Inputs, and Metrics

**Task owner: Paula.** Regression predicts recorded ADR from the 16 supervised inputs. It does not predict total booking cost or guarantee a quoted price. Every finite ADR is retained, including canceled bookings, zero rates, and extreme observations.

For actual rate $y_i$ and prediction $\hat y_i$ over $n$ bookings:

$$\mathrm{MAE}=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|$$

$$\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2}$$

$$R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}$$

MAE is the primary selection metric because it measures typical absolute rate error and is less dominated by an isolated extreme than RMSE. RMSE remains essential for tail sensitivity. MAE/RMSE have recorded ADR units; R² is dimensionless and can be negative.

<a id="sec-5-2"></a>
### 5.2 Baseline and Fixed-Configuration Comparisons

The initial Linear Regression pipeline uses scaled numeric preparation, one-hot categoricals, and training-only fitting. Its training MAE is 17.4007 and validation MAE is 18.1992. Validation RMSE is 54.9850 and R² is 0.2689. It produces 58 negative validation predictions, illustrating the limits of unconstrained least squares for a nonnegative recorded target.

Paula also compared fixed Histogram Gradient Boosting and regularized Random Forest configurations. These fixed-configuration experiments provide a reference for the subsequent systematic hyperparameter searches.

| Fixed-comparison candidate | Training MAE | Validation MAE | Validation RMSE | Validation R² |
| --- | --- | --- | --- | --- |
| linear_regression | 17.4007 | 18.1992 | 54.9850 | 0.2689 |
| hist_gradient_boosting_mae | 11.8819 | 15.0025 | 53.7516 | 0.3013 |
| random_forest_regularized | 5.7381 | 12.5223 | 52.8052 | 0.3257 |

The fixed-comparison forest has 100 trees and a minimum leaf size of five. The fixed-comparison HGB uses absolute-error loss and no internal early-stopping split. The best fixed comparison is the forest with validation MAE 12.5223, but this does not replace the original linear baseline or establish the final deployment choice.

Sources: [Initial baseline metrics](../outputs/regression/metrics.json), [fixed comparison table](../outputs/regression/comparison.csv), and [fixed-comparison methodology](../reports/regression_enhancement_m1.md).

<a id="fig-8"></a>

![Figure 8. Baseline linear-model residual diagnostics on validation.](figures/figure_08_residuals.png)

*Figure 8. Baseline linear-model residual diagnostics on validation.*

<a id="fig-9"></a>

![Figure 9. Initial fixed-configuration regression comparison; distinct from the systematic tuning study.](figures/figure_09_comparison.png)

*Figure 9. Initial fixed-configuration regression comparison; distinct from the systematic tuning study.*

<a id="fig-10"></a>

![Figure 10. Fixed-configuration Histogram Gradient Boosting validation residual diagnostics.](figures/figure_10_hist_gradient_boosting_mae_residuals.png)

*Figure 10. Fixed-configuration Histogram Gradient Boosting validation residual diagnostics.*

<a id="fig-11"></a>

![Figure 11. Fixed-configuration regularized Random Forest validation residual diagnostics.](figures/figure_11_random_forest_regularized_residuals.png)

*Figure 11. Fixed-configuration regularized Random Forest validation residual diagnostics.*

<a id="sec-5-3"></a>
### 5.3 Algorithms and Hyperparameter Tuning

Linear Regression estimates an additive relationship and provides an interpretable low-complexity reference. Random Forest averages decision trees to capture nonlinear interactions. Histogram Gradient Boosting sequentially fits trees and uses the absolute-error objective for this task.

| Family | Baseline settings relevant to comparison | Search space | Selected tuned setting |
| --- | --- | --- | --- |
| Linear Regression | `fit_intercept=True` | `fit_intercept ∈ {True, False}` | `False` |
| Random Forest | 40 trees, `max_features=0.7`, `min_samples_leaf=5` | `min_samples_leaf ∈ {2, 10}` | `2` |
| Histogram Gradient Boosting | `loss='absolute_error'`, `early_stopping=False`, default 31 leaves | `max_leaf_nodes ∈ {15, 63}` | `63` |

The three baselines, three two-configuration searches, and one fixed PCA experiment evaluate ten configurations and 50 CV fits, excluding the separate training-only refits. These deliberately bounded grids satisfy a systematic comparison within the declared budget; they do not establish globally optimal hyperparameters.

The following table reports training CV and validation separately. All validation metrics use 11,899 bookings.

| Candidate | CV MAE | Validation MAE | Validation RMSE | Validation R² | Refit seconds |
| --- | --- | --- | --- | --- | --- |
| linear_baseline | 17.5476 | 18.1992 | 54.9850 | 0.2689 | 1.0602 |
| linear_tuned | 17.5472 | 18.2012 | 54.9862 | 0.2689 | 1.0930 |
| forest_baseline | 11.3606 | 12.3869 | 52.6563 | 0.3295 | 5.0973 |
| forest_tuned | 10.9976 | 12.0596 | 52.5652 | 0.3318 | 4.6672 |
| boost_baseline | 13.5932 | 15.0025 | 53.7516 | 0.3013 | 2.4439 |
| boost_tuned | 12.7631 | 14.2773 | 53.4685 | 0.3087 | 2.7092 |
| linear_pca | 20.9441 | 23.4596 | 58.0918 | 0.1839 | 0.7527 |

Source: [Tuning comparison](../outputs/regression_m2/comparison.csv) and corresponding `*_cv.json` / `*_validation.json` records. Refit times are historical measurements, not current hardware benchmarks.

<a id="fig-12"></a>

![Figure 12. Regression training-CV and validation MAE comparison; lower is better.](figures/figure_12_comparison.png)

*Figure 12. Regression training-CV and validation MAE comparison; lower is better.*

The selected `forest_tuned` model has the lowest validation MAE, 12.0596. Lower validation MAE is the declared family-selection rule; the largest R² or a favorable outlier-excluded score is not substituted. Linear tuning changes MAE only slightly and does not improve its validation result. With full categorical encoding, intercept alternatives can yield almost identical predictions.

<a id="sec-5-4"></a>
### 5.4 PCA and Extreme-Value Analysis

The original and PCA linear experiments share population, folds, estimator settings, and preceding preprocessing. On the training refit, PCA reduces 50 prepared dimensions to 21 components, retaining 95.5044% of variance.

| Representation | Prepared dimensions | Retained components | CV MAE | Validation MAE |
| --- | ---: | ---: | ---: | ---: |
| Original prepared inputs | 50 | Not reduced | 17.5476 | 18.1992 |
| PCA | 50 | 21 | 20.9441 | 23.4596 |

PCA increases validation error. Preserving input variance does not guarantee preserving information most useful for predicting ADR, so the original representation is retained for the selected forest.

The validation maximum ADR is 5,400 at source row 8455, whereas the training maximum is 451.50. The selected tuned forest predicts approximately 79.09 for that validation booking. All reported validation scores include this record. For the initial linear model, the largest-rate residual contributes approximately 78.81% of total validation squared error. The baseline sensitivity calculation excluding this row is a diagnostic only; it is not the official RMSE or a model-selection population.

This explains why validation RMSE remains high even when typical absolute error improves. It also explains why the test RMSE can be much lower than validation RMSE without proving a model change or test-set tuning: the populations have different target tails. The selected forest produces zero negative predictions on both validation and test. No post-hoc prediction clipping is applied.

Evidence: [linear PCA record](../outputs/regression_m2/linear_pca_cv.json), [forest validation](../outputs/regression_m2/forest_tuned_validation.json), and [baseline extreme-value diagnostics](../outputs/regression/comparison.json).

<a id="sec-5-5"></a>
### 5.5 Frozen Model, Final Test, and Inference

The selected model is RandomForestRegressor with 40 trees, `min_samples_leaf=2`, `max_features=0.7`, seed 42, and original tree-family preprocessing. Its frozen fit uses training only.

| Final-test metric | Result |
| --- | ---: |
| Evaluated bookings | 11,899 |
| MAE | 11.5966 |
| RMSE | 19.1787 |
| R² | 0.7952 |
| Negative predictions | 0 |

Source: [regression final test](../outputs/regression_m2/final_test.json). This is the selected model's final evaluation, not another candidate search.

The complete inference artifact is `outputs/regression_m2/regression.joblib`, accompanied by `freeze.json` and the selected validation record. The artifact contains fitted preprocessing and the regressor, so a new booking undergoes exactly the saved transformations. The shared booking validator enforces the 16-field contract. The loader checks model integrity; the application additionally verifies the frozen validation evidence and policy compatibility.

The freeze file contains three example bookings with predicted ADR approximately 67.5734, 69.1584, and 68.1253. A historical reproduction receipt records successful reload checks in two fresh processes and all seven development candidates reproducing their stored metrics within the declared tolerance. These checks describe the recorded reproduction environment and do not constitute a new training or final-test run.

Evidence: [freeze record](../outputs/regression_m2/freeze.json), [development reproduction](../outputs/regression_m2/development_reproduction.json), [implementation](../src/regression/milestone2.py), and [owner report](../reports/regression_m2.md).

<a id="sec-6"></a>
## 6. Classification: Booking Cancellation

<a id="sec-6-1"></a>
### 6.1 Objective, Inputs, and Metrics

**Task owner: Youssef.** The binary target is `IsCanceled`, with cancellation as positive class 1 and noncancellation as class 0. All frozen subset rows with valid binary labels are used; invalid labels stop processing rather than being silently recoded. The 16 inputs are the same source fields used by regression, but the classifier has its own fitted pipeline.

For a saved positive-class probability $p$ and threshold $t$, the decision is $\hat y=1$ when $p\geq t$, otherwise $\hat y=0$.

$$\mathrm{Precision}=\frac{TP}{TP+FP},\qquad \mathrm{Recall}=\frac{TP}{TP+FN}$$

$$F_1=\frac{2\,\mathrm{Precision}\,\mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}},\qquad \mathrm{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN}$$

Recall measures identified cancellations; precision measures the reliability of cancellation alerts. F1 balances both. ROC-AUC evaluates score ranking over false-positive/true-positive trade-offs. Average precision summarizes precision-recall ranking using `average_precision_score`; it is not labeled trapezoidal PR-AUC. None of these measures alone proves calibrated probabilities or operational benefit.

<a id="sec-6-2"></a>
### 6.2 Initial Baseline

The original Logistic Regression uses `C=1.0`, `solver='lbfgs'`, `max_iter=2000`, no class weighting, and fixed threshold 0.50. Its validation results are:

| Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
| --- | --- | --- | --- | --- | --- |
| 0.5753 | 0.4639 | 0.1152 | 0.1846 | 0.6394 | 0.5193 |

| Actual / predicted | Not canceled (0) | Canceled (1) |
| --- | ---: | ---: |
| Not canceled (0) | 6,273 | 661 |
| Canceled (1) | 4,393 | 572 |

Only 572 of 4,965 cancellations are detected at the fixed threshold. Accuracy is below the validation majority-class reference of approximately 0.5827. This supplies a weak but reproducible starting point, motivating alternative families, class weighting, and development-only threshold selection.

Source: [baseline classification metrics](../outputs/classification/metrics.json).

<a id="fig-13"></a>

![Figure 13. Baseline Logistic Regression validation confusion matrix at threshold 0.50.](figures/figure_13_confusion_matrix.png)

*Figure 13. Baseline Logistic Regression validation confusion matrix at threshold 0.50.*

<a id="sec-6-3"></a>
### 6.3 Algorithms and Hyperparameter Tuning

Logistic Regression remains the linear probability-ranking reference. Random Forest captures nonlinear interactions through a tree ensemble. Histogram Gradient Boosting provides a sequential tree-based alternative. Each family receives a baseline and an exhaustive grid search under the same group-aware training protocol.

| Family | Search space | Selected tuned parameters |
| --- | --- | --- |
| Logistic Regression | `C ∈ {0.1, 1.0, 10.0}`; `class_weight ∈ {None, balanced}` | `C=1.0`, `class_weight='balanced'` |
| Random Forest | `max_depth ∈ {12, None}`; `min_samples_leaf ∈ {1, 5}`; `class_weight ∈ {None, balanced}` | `max_depth=None`, `min_samples_leaf=5`, `class_weight='balanced'` |
| Histogram Gradient Boosting | `max_leaf_nodes ∈ {15, 31}`; `learning_rate ∈ {0.05, 0.1}`; `class_weight ∈ {None, balanced}` | `max_leaf_nodes=31`, `learning_rate=0.05`, `class_weight='balanced'` |

The forest uses 100 trees and one estimator worker. HGB disables early stopping. Baselines use the fixed untuned settings; class weighting is a search parameter rather than an undocumented global change.

There are 27 configurations and 135 training CV fits across three baselines, the three tuned grids (6+8+8), and fixed PCA/LDA logistic experiments. The eight resulting candidate pipelines are compared on validation.

| Candidate | CV F1 | Validation F1 at 0.50 | Selected threshold | Validation F1 at selected threshold |
| --- | --- | --- | --- | --- |
| logistic_baseline | 0.7168 | 0.1846 | 0.15 | 0.6310 |
| logistic_tuned | 0.7178 | 0.3348 | 0.20 | 0.6313 |
| forest_baseline | 0.7081 | 0.3941 | 0.10 | 0.6210 |
| forest_tuned | 0.7383 | 0.3107 | 0.20 | 0.6553 |
| boost_baseline | 0.7315 | 0.1968 | 0.20 | 0.6534 |
| boost_tuned | 0.7406 | 0.2575 | 0.25 | 0.6497 |
| logistic_pca | 0.7099 | 0.1851 | 0.15 | 0.6308 |
| logistic_lda | 0.6987 | 0.1544 | 0.15 | 0.6215 |

Source: [Classification development comparison](../outputs/classification_m2_youssef_20261206/comparison.csv). CV uses the estimator decision rule; the two validation F1 columns use the indicated probability thresholds.

| Candidate | Validation accuracy at 0.50 | Precision at 0.50 | Recall at 0.50 | ROC-AUC | Average precision |
| --- | --- | --- | --- | --- | --- |
| logistic_baseline | 0.5753 | 0.4639 | 0.1152 | 0.6394 | 0.5193 |
| logistic_tuned | 0.5879 | 0.5129 | 0.2485 | 0.6397 | 0.5195 |
| forest_baseline | 0.6387 | 0.6563 | 0.2816 | 0.6921 | 0.6088 |
| forest_tuned | 0.6301 | 0.6986 | 0.1998 | 0.7216 | 0.6321 |
| boost_baseline | 0.6110 | 0.7105 | 0.1142 | 0.7121 | 0.6169 |
| boost_tuned | 0.6143 | 0.6541 | 0.1603 | 0.7055 | 0.6078 |
| logistic_pca | 0.5774 | 0.4739 | 0.1150 | 0.6354 | 0.5192 |
| logistic_lda | 0.5620 | 0.3970 | 0.0959 | 0.6179 | 0.4865 |

All rows in this second table use validation probability ranking, with accuracy/precision/recall calculated at 0.50. They are not the metrics at each candidate’s selected threshold.

<a id="fig-14"></a>

![Figure 14. Classification development comparison: CV F1, validation F1 at 0.50, and validation F1 at each selected threshold.](figures/figure_14_comparison.png)

*Figure 14. Classification development comparison: CV F1, validation F1 at 0.50, and validation F1 at each selected threshold.*

<a id="sec-6-4"></a>
### 6.4 Original, PCA, and LDA Comparison

The dimensionality-reduction study uses the same fixed Logistic Regression estimator settings and preceding preprocessing, rather than comparing differently tuned models and attributing all changes to the reducer.

| Representation | Full-training prepared inputs | Components | CV F1 | Validation F1 at 0.50 |
| --- | ---: | ---: | ---: | ---: |
| Original | 50 | Not reduced | 0.7168 | 0.1846 |
| PCA | 50 | 21 | 0.7099 | 0.1851 |
| LDA | 50 | 1 | 0.6987 | 0.1544 |

PCA retains approximately 95.50% of prepared-input variance. LDA has one discriminant dimension because the target has two classes. PCA changes default-threshold validation F1 only slightly, while LDA reduces it. Neither representation wins the full validation candidate/threshold comparison, so the deployed classifier uses the original tree-prepared representation.

Evidence: [original record](../outputs/classification_m2_youssef_20261206/logistic_baseline_cv.json), [PCA record](../outputs/classification_m2_youssef_20261206/logistic_pca_cv.json), and [LDA record](../outputs/classification_m2_youssef_20261206/logistic_lda_cv.json).

<a id="sec-6-5"></a>
### 6.5 Threshold Selection and Validation Evidence

CV selects hyperparameters by mean positive-class F1 using each estimator's prediction rule. A separate validation comparison then evaluates the eight candidates at 17 thresholds from 0.10 to 0.90 in increments of 0.05, giving 136 candidate-threshold operating points. These are evaluations of saved candidate scores, not 136 extra model fits.

The rule selects maximum validation F1, breaking ties by the threshold nearest 0.50, then declaration order, then the lower threshold. The winner is `forest_tuned` at **0.20**, with validation F1 **0.6553**, precision **0.5202**, recall **0.8852**, ROC-AUC **0.7216**, and average precision **0.6321**.

Lowering the threshold increases detected cancellations and false alarms. Tuning does not improve every default-threshold metric: the tuned forest's F1 at 0.50 is lower than the forest baseline's, even though its selected-threshold validation F1 is higher. The report therefore retains both operating points.

The selected forest's CV F1 is **0.7383**, while validation F1 at 0.50 is **0.3107**. Threshold selection raises validation F1 but does not establish that the underlying CV/validation difference has disappeared. This substantial gap, the reuse of validation for selection, and possible calibration/population differences limit deployment claims. The existing experiments do not identify a single confirmed cause.

Sources: [threshold comparison](../outputs/classification_m2_youssef_20261206/threshold_comparison.csv), [selected validation record](../outputs/classification_m2_youssef_20261206/forest_tuned_validation.json), and [freeze](../outputs/classification_m2_youssef_20261206/freeze.json).

<a id="fig-15"></a>

![Figure 15. Validation ROC curves for the declared development candidates; not final-test curves.](figures/figure_15_roc.png)

*Figure 15. Validation ROC curves for the declared development candidates; not final-test curves.*

<a id="fig-16"></a>

![Figure 16. Validation precision-recall curves for the declared development candidates; average precision is reported separately.](figures/figure_16_pr.png)

*Figure 16. Validation precision-recall curves for the declared development candidates; average precision is reported separately.*

<a id="sec-6-6"></a>
### 6.6 Final Test and Saved Inference

The frozen classifier is a 100-tree RandomForestClassifier with unlimited depth, minimum leaf size five, balanced class weights, `max_features='sqrt'`, seed 42, and original tree-family preprocessing. Its fit pool is training only; the classification class order is `[0, 1]` and positive class is 1.

| Final-test metric | Final-test result |
| --- | ---: |
| Bookings | 11,899 |
| Accuracy | 0.6127 |
| Precision | 0.5210 |
| Recall | 0.8880 |
| F1 | 0.6567 |
| ROC-AUC | 0.7237 |
| Average precision | 0.6297 |

| Actual / predicted | Not canceled (0) | Canceled (1) |
| --- | ---: | ---: |
| Not canceled (0) | 2,881 | 4,053 |
| Canceled (1) | 556 | 4,409 |

The matrix totals 11,899 bookings and reproduces the reported threshold-dependent accuracy, precision, recall, and F1 after rounding. The model detects 4,409 cancellations but also flags 4,053 noncanceled bookings. High recall therefore carries a substantial alert burden; operational value depends on intervention costs and capacity, which are not measured here.

Source: [final-test record](../outputs/classification_m2_youssef_20261206/final_test.json).

<a id="fig-17"></a>

![Figure 17. Frozen Random Forest final-test confusion matrix at threshold 0.20.](figures/figure_17_final_test_confusion.png)

*Figure 17. Frozen Random Forest final-test confusion matrix at threshold 0.20.*

<a id="fig-18"></a>

![Figure 18. Saved validation/final-test comparison for the frozen classifier. Similarity across these random subsets does not establish future-period generalization.](figures/figure_18_validation_final_comparison.png)

*Figure 18. Saved validation/final-test comparison for the frozen classifier. Similarity across these random subsets does not establish future-period generalization.*

The inference bundle is `outputs/classification_m2_youssef_20261206/classification.joblib`, with matching `freeze.json` and validation evidence. Integrity checks verify the artifact, validation record, saved threshold, and class order. The application also checks configuration compatibility. Predictions use the probability for class 1, not a presumed column position without checking class order.

Historical handoff evidence records repeat-load consistency, unknown Children handling, unseen categorical input support, and rejection of negative counts, missing required fields, and outcome leakage. A demonstration booking with unknown Children has stored cancellation probability approximately 0.1221 and therefore label 0 at threshold 0.20. Probability calibration has not been demonstrated; displayed probabilities remain model estimates.

Evidence: [inference examples](../outputs/classification_m2_youssef_20261206/inference_examples.json), [handoff checks](../outputs/classification_m2_youssef_20261206/inference_handoff_checks.json), [implementation](../src/classification/milestone2.py), and [owner report](../reports/classification_m2_youssef.txt).

<a id="sec-7"></a>
## 7. Clustering: Booking Groups and Assignment

<a id="sec-7-1"></a>
### 7.1 Purpose and Initial Baseline

**Task owner: Aya.** Clustering describes similarity in booking planning horizon, season, party composition, products, channels, and previous-guest status. These are booking segments, not unique customers, because H2 supplies no customer identifier for this analysis. Cancellation, ADR, and final-status fields do not enter clustering models or determine candidate scores.

The 11 inputs receive an independently fitted clustering preprocessor, producing 45 dense features. The initial baseline uses K-Means with three clusters, k-means++ initialization, ten initializations, seed 42, maximum 300 iterations, tolerance 0.0001, and Lloyd updates. All 55,532 training bookings participate.

| Baseline measure | Result | Evaluation population |
| --- | ---: | --- |
| Silhouette | 0.2449 | Fixed uniform sample of 3,000 training rows |
| Davies–Bouldin | 1.8343 | All 55,532 training rows |
| Inertia | 337,341.3915 | All training rows |

| Baseline cluster | Bookings | Share | Median lead time | Mean adults | Mean children | Repeated-guest proportion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 39,945 | 71.93% | 131 days | 1.940 | 0.004 | 0% |
| 1 | 1,328 | 2.39% | 5 days | 1.373 | 0.023 | 100% |
| 2 | 14,259 | 25.68% | 11 days | 1.571 | 0.253 | 0% |

One cluster contains every repeated-guest training booking. This reveals strong influence from standardizing a rare binary variable; it is not proof of a validated loyalty segment. The baseline PCA retains approximately 32.02% of variance in two components, and the figure displays 10,000 sampled training bookings. Metrics use the full prepared feature space, not the projection.

Evidence: [baseline metrics](../outputs/clustering/metrics.json), [profiles](../outputs/clustering/cluster_profiles.csv), and [baseline methodology](../reports/clustering_m1.md).

<a id="fig-19"></a>

![Figure 19. Baseline K-Means cluster sizes on the full training population.](figures/figure_19_cluster_sizes.png)

*Figure 19. Baseline K-Means cluster sizes on the full training population.*

<a id="fig-20"></a>

![Figure 20. Baseline training-fitted PCA display; a 2D projection does not preserve all clustering distances.](figures/figure_20_pca_clusters.png)

*Figure 20. Baseline training-fitted PCA display; a 2D projection does not preserve all clustering distances.*

<a id="sec-7-2"></a>
### 7.2 Representations and Search Protocol

K-Means minimizes within-cluster squared distances around centroids. Agglomerative clustering successively merges groups according to a linkage rule and produces a hierarchy. Gaussian Mixture Models (GMMs) approximate the prepared distribution using mixtures of Gaussian components and supply native assignment probabilities/labels.

Two distance representations are compared:

| Representation | Construction | Interpretation |
| --- | --- | --- |
| `shared` | Training-fitted standard numeric scaling, LeadTime log1p, and one-hot categories | Preserves the original uncapped representation |
| `bounded3` | Same shared preparation, then cap standardized numerical outputs to [-3, 3] | Limits numeric influence while retaining every row and leaving one-hot outputs unchanged |

The constant bound of three is declared before the final comparison search. It changes feature influence, including legitimate rare indicators, rather than proving observations erroneous. The earlier outlier investigation informed this experiment, so the search is development evidence rather than independent confirmation of the geometry.

| Numeric output | Training values outside ±3 | Largest absolute standardized value |
| --- | ---: | ---: |
| LeadTime | 0 | 2.733 |
| Adults | 232 | 4.408 |
| Children | 1,067 | 9.080 |
| Babies | 198 | 120.030 |
| IsRepeatedGuest | 1,328 | 6.389 |

The shared comparison sample contains a booking with ten babies. Unbounded hierarchical candidates isolate at least one one-booking group. This motivates eligibility constraints as well as a bounded alternative; a high silhouette alone need not imply a useful segmentation.

The preprocessor is fitted on all training rows and reused for a conditional comparison on the same 5,000 uniformly sampled training bookings for every algorithm. Silhouette uses one fixed 3,000-row sample within those bookings; Davies–Bouldin uses all 5,000 comparison rows. Validation and test play no role in clustering fitting, scoring, stability, or PCA fitting.

| Algorithm | Baseline | Exhaustive search per representation |
| --- | --- | --- |
| K-Means | K=3, k-means++, `n_init=10` | K=2–8: seven configurations |
| Agglomerative | Ward, K=3, Euclidean distance | Ward/complete/average × K=2–6: fifteen configurations |
| GMM | Three diagonal components, `reg_covar=0.001` | Components=2–6 × diagonal/tied covariance × regularization={0.001, 0.01}: twenty configurations |

There are **84 search configurations**, 42 for each representation; fixed baseline slots are drawn from those searched configurations and are reported separately, so they are not additional search configurations. Search seeds remain 42. GMM uses three initializations and a maximum of 300 iterations. Likelihood, AIC, and BIC are saved diagnostics, not cancellation-based selection criteria.

An eligible solution must converge, populate every requested cluster, have a minimum cluster share of 1%, a maximum cluster share of 95%, and finite silhouette/DB scores. Within each algorithm/representation, ranking favors higher silhouette, then lower DB, fewer groups, and serialized parameters. Final selection prefers eligible optimized candidates with mean stability ARI at least 0.7, then applies the geometry ranking. These size/stability rules express this project's objective, not universal validity thresholds.

For a booking $i$, silhouette is $(b_i-a_i)/\max(a_i,b_i)$, where $a_i$ measures within-group distance and $b_i$ measures nearest-other-group distance. Higher is better. Davies–Bouldin averages each cluster's largest within-scatter/between-center similarity; lower is better. Both depend on the chosen representation.

Evidence: [protocol](../outputs/clustering_m2/final_20261209/protocol.json), [comparison sample](../outputs/clustering_m2/final_20261209/comparison_sample.csv), and [outlier sensitivity](../outputs/clustering_m2/final_20261209/outlier_sensitivity.csv).

<a id="sec-7-3"></a>
### 7.3 Baseline and Optimized Results

The following results all refer to the 5,000-booking comparison population, with sampled silhouette as specified above.

| Representation | Algorithm | Stage | Settings | Silhouette | Davies–Bouldin | Mean stability ARI | Eligible |
| --- | --- | --- | --- | --- | --- | --- | --- |
| shared | kmeans | baseline | {n_clusters: 3} | 0.5759 | 0.4858 | 0.4654 | No |
| shared | kmeans | optimized | No eligible configuration | Unavailable | Unavailable | Unavailable | No |
| shared | agglomerative | baseline | {linkage: ward, n_clusters: 3} | 0.5712 | 0.4770 | 0.4496 | No |
| shared | agglomerative | optimized | No eligible configuration | Unavailable | Unavailable | Unavailable | No |
| shared | gmm | baseline | {covariance_type: diag, n_components: 3, reg_covar: 0.001} | 0.2830 | 1.9928 | 0.9691 | No |
| shared | gmm | optimized | {covariance_type: tied, n_components: 2, reg_covar: 0.001} | 0.3576 | 2.4261 | 0.6562 | Yes |
| bounded3 | kmeans | baseline | {n_clusters: 3} | 0.1483 | 2.1394 | 1.0000 | Yes |
| bounded3 | kmeans | optimized | {n_clusters: 2} | 0.2210 | 1.8542 | 0.9271 | Yes |
| bounded3 | agglomerative | baseline | {linkage: ward, n_clusters: 3} | 0.2416 | 1.6187 | 0.9107 | Yes |
| bounded3 | agglomerative | optimized | {linkage: ward, n_clusters: 3} | 0.2416 | 1.6187 | 0.9107 | Yes |
| bounded3 | gmm | baseline | {covariance_type: diag, n_components: 3, reg_covar: 0.001} | 0.1226 | 2.8349 | 0.6131 | Yes |
| bounded3 | gmm | optimized | {covariance_type: diag, n_components: 2, reg_covar: 0.01} | 0.2112 | 3.0122 | 1.0000 | Yes |

Source: [comparison table](../outputs/clustering_m2/final_20261209/comparison.csv). Unavailable optimized slots mean that no searched candidate satisfied eligibility; an unavailable metric is not zero.

Bounded K-Means improves silhouette from 0.1483 to 0.2210 by selecting two groups. Bounded hierarchy retains Ward with three groups, so its search finds no improvement over the baseline score of 0.2416. Bounded GMM selects two diagonal components with regularization 0.01: silhouette improves to 0.2112, while DB worsens to 3.0122. Optimization therefore does not improve every metric.

The shared optimized GMM achieves silhouette 0.3576 but mean initialization ARI 0.6562, below the declared 0.7 preference. Shared K-Means and hierarchy produce no eligible optimized configuration. The final **analysis winner** is bounded Ward with three groups, based on the declared eligibility, stability, and ranking rules rather than the largest raw silhouette in the entire table.

<a id="fig-21"></a>

![Figure 21. Saved bounded-representation internal-metric comparison.](figures/figure_21_bounded3_metrics.png)

*Figure 21. Saved bounded-representation internal-metric comparison.*

<a id="fig-22"></a>

![Figure 22. Saved shared-representation metric comparison; high scores must be interpreted with eligibility and stability.](figures/figure_22_shared_metrics.png)

*Figure 22. Saved shared-representation metric comparison; high scores must be interpreted with eligibility and stability.*

<a id="sec-7-4"></a>
### 7.4 Stability and Hierarchy Interpretation

For K-Means and GMM, seeds 42, 7, 21, 84, and 123 generate ten pairwise ARI comparisons on the same comparison population. Adjusted Rand Index compares partitions independently of their arbitrary numerical IDs. This measures initialization consistency, not temporal reliability.

Hierarchy is deterministic for a fixed sample and order. Instead of repeating seeds without changing data, three 80% subsamples are reclustered. ARI compares each subsample with the full reference on its rows and each pair on overlapping rows, giving six comparisons. Preprocessing remains fixed on all training rows, so this is not an end-to-end refitted-preprocessor resampling study.

The bounded Ward analysis winner has mean subsampling ARI **0.9107** and minimum **0.8230**. The separate bounded K-Means candidate has mean initialization ARI **0.9271**. These values measure different perturbations and are not interchangeable.

| Hierarchy group | Bookings | Share | Mean adults | Mean children | Median lead time | Descriptive interpretation |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 3,692 | 73.84% | 2.057 | 0.002 | 102 days | Mainly larger adult parties with longer planning horizons; 91.87% TA/TO channel |
| 1 | 1,075 | 21.50% | 1.012 | 0.000 | 40 days | Mainly one-adult bookings; 8.09% returning guests |
| 2 | 233 | 4.66% | 1.828 | 1.429 | 50 days | Bookings with children; 75.11% Online TA market segment |

These are source-unit profiles, not inferred customer identities. Observed missing values are excluded from numerical summaries and counted separately. Groups do not represent measured profitability, cancellation risk, or validated customer personas.

Evidence: [selection and stability](../outputs/clustering_m2/final_20261209/selection.json), [Ward numeric profiles](../outputs/clustering_m2/final_20261209/bounded3_agglomerative_optimized_profiles.csv), and [Ward categorical profiles](../outputs/clustering_m2/final_20261209/bounded3_agglomerative_optimized_categories.csv).

<a id="fig-23"></a>

![Figure 23. All bounded baseline/optimized clustering slots displayed in shared comparison-sample PCA coordinates. PCA is for visualization only.](figures/figure_23_bounded3_comparison_pca.png)

*Figure 23. All bounded baseline/optimized clustering slots displayed in shared comparison-sample PCA coordinates. PCA is for visualization only.*

<a id="fig-24"></a>

![Figure 24. Bounded Ward hierarchy on the comparison sample, displaying the last 30 branches.](figures/figure_24_bounded3_agglomerative_optimized_dendrogram.png)

*Figure 24. Bounded Ward hierarchy on the comparison sample, displaying the last 30 branches.*

<a id="sec-7-5"></a>
### 7.5 Full-Training Assignment Pipeline

The hierarchy winner has no native new-booking `predict` method. A separate bounded two-group K-Means model is selected for assignment and fitted on all 55,532 training bookings. It is not a surrogate claiming to reproduce the three hierarchical groups.

| Full-training model | Sampled silhouette | Davies–Bouldin on all training rows |
| --- | ---: | ---: |
| Bounded K-Means, K=2 | 0.2181 | 2.0953 |
| Bounded GMM, two diagonal components, regularization 0.01 | 0.2014 | 2.9109 |

These full-training scores must not be substituted for the earlier 5,000-booking comparison scores. The final refits do not perform an additional seed search; previously reported stability describes the comparison sample.

| Saved K-Means assignment group | Bookings | Share | Median lead time | Mean adults | Returning-guest proportion |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 40,285 | 72.54% | 111 days | 2.064 | 0.62% |
| 1 | 15,247 | 27.46% | 18 days | 1.216 | 7.08% |

The two groups provide a broader assignment partition than the three-group hierarchy. Numeric IDs are arbitrary and meaningful only relative to the saved fitted artifact.

The local bundle under `artifacts/clustering_m2/final_20261209/` contains `assignment_pipeline.joblib`, `metadata.json`, `training_assignments.csv`, and `visualization_pca.joblib`. The assignment pipeline combines a feature-schema guard, the fitted shared preprocessor, the numeric bounding transform, and fitted K-Means. The CLI validates the saved eleven-field contract, checks pipeline integrity, and predicts without refitting.

Source: [full-training numeric profiles](../outputs/clustering_m2/final_20261209/full_bounded3_kmeans_profiles.csv), [results](../outputs/clustering_m2/final_20261209/results.json), and [assignment implementation](../src/clustering/complete.py). Local artifacts remain outside Git, so no downloadable model binary is implied by the repository links.

<a id="fig-25"></a>

![Figure 25. Final full-training K-Means assignment visualization and sizes. The PCA display fits 55,532 rows and shows a reproducible 10,000-row sample.](figures/figure_25_final_clusters.png)

*Figure 25. Final full-training K-Means assignment visualization and sizes. The PCA display fits 55,532 rows and shows a reproducible 10,000-row sample.*

The final assignment display PCA retains approximately **22.14%** and **17.08%** in its two axes, totaling **39.22%**. Its purpose is visualization; clustering and metric computation do not use these two components.

<a id="sec-7-6"></a>
### 7.6 Visualizations and Earlier Investigations

Earlier full-training K-Means count/stability investigations and an unbounded hierarchy comparison are preserved as development history. In that earlier K-Means study, K=4 has mean initialization ARI approximately 0.9098; it is not the final selected assignment count. Their populations, representations, and evaluation stages differ from the final bounded comparison, so their scores are not pooled into one leaderboard.

<a id="fig-26"></a>

![Figure 26. Earlier full-training K-Means K investigation; historical development evidence rather than the final model-selection experiment.](figures/figure_26_k_comparison.png)

*Figure 26. Earlier full-training K-Means K investigation; historical development evidence rather than the final model-selection experiment.*

<a id="fig-27"></a>

![Figure 27. Earlier unbounded hierarchical comparison, retained to document the development investigation.](figures/figure_27_comparison_pca.png)

*Figure 27. Earlier unbounded hierarchical comparison, retained to document the development investigation.*

<a id="fig-28"></a>

![Figure 28. Final shared-representation comparison panels, documenting the sensitivity that motivated the bounded interpretation.](figures/figure_28_shared_comparison_pca.png)

*Figure 28. Final shared-representation comparison panels, documenting the sensitivity that motivated the bounded interpretation.*

Additional historical dendrograms are available for [Ward](../outputs/clustering_m2/agglomerative_20261209/dendrogram_ward.png), [complete](../outputs/clustering_m2/agglomerative_20261209/dendrogram_complete.png), and [average](../outputs/clustering_m2/agglomerative_20261209/dendrogram_average.png) linkage. The final shared Ward [baseline dendrogram](../outputs/clustering_m2/final_20261209/shared_agglomerative_baseline_dendrogram.png) and bounded [baseline dendrogram](../outputs/clustering_m2/final_20261209/bounded3_agglomerative_baseline_dendrogram.png) are also retained. Baseline and optimized bounded Ward select the same setting; duplicate images are not evidence of an additional improvement.

Full methodology and earlier-run context: [clustering owner report](../reports/clustering_m2.md), [K-Means stability summary](../outputs/clustering_m2/kmeans_stability_20261209/summary.csv), and [clustering usage guide](../docs/clustering_m2_guide.md).

<a id="sec-8"></a>
## 8. Integrated Application and System Architecture

<a id="sec-8-1"></a>
### 8.1 System Architecture

The City Hotel Booking application integrates the project's saved experimental evidence and fitted supervised pipelines in a local Streamlit web interface. Its six pages connect dataset understanding, model comparison, clustering interpretation, and new-booking prediction within one workflow.

The system separates two operations: **displaying saved results** and **running inference on a new booking**. Result pages read existing JSON, CSV, and figure files. Booking Prediction loads the original frozen regression and classification pipelines and applies their fitted preprocessing. Neither operation starts a new hyperparameter search or model-training run.

```mermaid
flowchart TD
    A["H2 source and identity checks"] --> B["Frozen grouped split"]
    B --> R["Regression: 16 inputs"]
    B --> C["Classification: 16 inputs"]
    B --> K["Clustering: 11 inputs"]
    R --> E["Saved comparisons and frozen pipelines"]
    C --> E
    K --> E
    E --> V["Streamlit saved-result pages"]
    E --> I["Validated new-booking inference"]
```

*Diagram 1. Project architecture. Each task retains its own fitted preprocessing and model, while shared interfaces support consistent integration.*

The application is implemented in `app/dashboard.py` and is accessed through a browser after local launch. Shared experiment and input-validation modules retain their original responsibilities; the dashboard integrates them rather than replacing task-owner implementations.

<a id="sec-8-2"></a>
### 8.2 Navigation and Overview

A persistent sidebar provides access to the six pages. A common university/project header and consistent result cards maintain continuity across the interface.

| Page | Purpose | Main content |
| --- | --- | --- |
| Overview | Summarize the dataset and selected results | Frozen subset sizes, regression/classification test scores, and clustering analysis scores |
| Data Analysis | Explore source characteristics | Saved EDA figures and summary tables |
| Regression | Compare ADR models | Baseline/tuned and PCA views, search details, and final-test metrics |
| Classification | Compare cancellation models | Baseline/tuned and PCA/LDA views, threshold context, and final-test metrics |
| Clustering | Interpret booking groups | Representation/algorithm comparisons, profiles, and assignment-group visualizations |
| Booking Prediction | Evaluate a submitted booking | Saved-pipeline ADR estimate, cancellation probability, and frozen-threshold label |

The Overview page displays 79,330 bookings divided into 55,532 training, 11,899 validation, and 11,899 test bookings. Its task cards distinguish supervised held-out test results from clustering analysis on a 5,000-booking training sample. This avoids presenting all displayed metrics as if they came from one evaluation population.

<a id="fig-29"></a>

![Figure 29. Application Overview with frozen split counts and the selected regression, classification, and clustering summaries.](figures/application_overview.webp)

*Figure 29. Application Overview with frozen split counts and the selected regression, classification, and clustering summaries.*

<a id="sec-8-3"></a>
### 8.3 Data Analysis and Model Comparison Pages

**Data Analysis.** A visualization selector exposes the saved descriptive plots, including cancellation balance, ADR distribution, monthly arrivals, missing values, market segments, lead time/stay length, and reserved-room distributions. Expandable summary tables provide the corresponding source context. Figure 30 shows the cancellation-balance view. These descriptive counts remain separate from model predictions.

<a id="fig-30"></a>

![Figure 30. Data Analysis page showing the saved source cancellation-balance visualization.](figures/application_data_analysis.webp)

*Figure 30. Data Analysis page showing the saved source cancellation-balance visualization.*

**Regression.** The page identifies the target as recorded Average Daily Rate and separates Model Comparison from Final Test. Experiment selectors show baseline versus tuned candidates, dimensionality reduction, or all experiments. The comparison view distinguishes training-CV MAE from validation MAE; supporting tables and search details retain the settings behind each result. The final-test view displays the frozen regressor's evaluation rather than training another model.

<a id="fig-31"></a>

![Figure 31. Regression page with Model Comparison and Final Test tabs and the baseline-versus-tuned comparison view.](figures/application_regression.webp)

*Figure 31. Regression page with Model Comparison and Final Test tabs and the baseline-versus-tuned comparison view.*

**Classification.** The page identifies cancellation as positive class 1 and uses the same comparison/final-test organization. Its development chart distinguishes validation F1 at the default 0.50 threshold from validation F1 at each candidate's selected threshold. Original/PCA/LDA comparisons and saved search settings remain accessible. The final-test view uses the frozen classifier and threshold of 0.20, with the metrics and confusion matrix discussed in Section 6.

<a id="fig-32"></a>

![Figure 32. Classification page with experiment selectors and the development F1 comparison; this is distinct from the frozen final-test evaluation.](figures/application_classification.webp)

*Figure 32. Classification page with experiment selectors and the development F1 comparison; this is distinct from the frozen final-test evaluation.*

**Clustering.** The page explicitly labels the analysis winner as Agglomerative/Ward with three clusters and the saved assignment model as K-Means with two clusters. Algorithm Comparison supports the bounded and original shared representations, while Booking Groups presents full-training assignment results and profiles. Figure 33 shows the bounded comparison view. The page therefore preserves the distinction between hierarchy analysis and reusable assignment instead of implying that they are the same partition.

<a id="fig-33"></a>

![Figure 33. Clustering page identifying the three-group hierarchy analysis and separate two-group assignment model, with the bounded algorithm-comparison view.](figures/application_clustering.webp)

*Figure 33. Clustering page identifying the three-group hierarchy analysis and separate two-group assignment model, with the bounded algorithm-comparison view.*

The selected captures document the user interface. Exact experiment values and complete plots remain in the corresponding task sections; partially visible chart axes or shortened interface labels are not used to derive additional numerical results. New-booking clustering assignment is available through `main.py cluster predict`; the web prediction form currently returns regression and classification outputs.

<a id="sec-8-4"></a>
### 8.4 Booking Input and Saved-Pipeline Inference

The Booking Prediction page collects the active supervised inputs in a three-column form. A selected arrival date supplies the arrival year, month, and day, while arrival week remains a separate source/PMS value. Party composition, requested room/meal codes, booking channels, customer type, returning-guest status, and prior booking counts complete the input contract.

Children status explicitly distinguishes **Unknown** from **Known count**. Selecting Unknown passes a missing value to the fitted pipeline, even when the inactive count control shows zero. This preserves the difference between an unknown count and a known absence of children.

<a id="fig-34"></a>

![Figure 34. Complete booking-input form, including separate unknown-Children status and the Predict Booking submission control.](figures/application_booking_form.webp)

*Figure 34. Complete booking-input form, including separate unknown-Children status and the Predict Booking submission control.*

The submitted booking passes through the shared validator before either model is used. Validation checks required fields, finite whole-number counts and ranges, categorical text, and a valid arrival date; it rejects unexpected fields and outcomes. The saved encoder handles unseen nonempty categories without refitting. Dates outside the source period receive an extrapolation notice.

```mermaid
flowchart TD
    A["Submitted booking"] --> B["Shared field and date validation"]
    B --> C{"Valid input?"}
    C -->|No| D["Field errors"]
    C -->|Yes| E["Verify and load saved pipelines"]
    E --> R["Saved regression preprocessing and model"]
    E --> F["Saved classifier preprocessing and model"]
    R --> O["Finite ADR output check"]
    F --> T["Class-1 probability and frozen 0.20 threshold"]
    O --> V["Display submitted-booking results"]
    T --> V
```

*Diagram 2. Booking-prediction workflow. All learned preprocessing and model parameters are reused from saved pipelines; no fit or search occurs during submission.*

<a id="sec-8-5"></a>
### 8.5 Demonstrated Booking and Prediction Results

The supplied application captures show one complete submitted-booking example with the following inputs:

| Input group | Submitted value |
| --- | --- |
| Arrival date | 15 July 2017: year 2017, month July, day 15 |
| Arrival week and lead time | Source week 28; lead time 21 days |
| Party composition | Two adults, Children unknown, zero babies |
| Requested products | Meal code BB; reserved room code A |
| Booking channel | Market segment Direct; distribution channel Direct |
| Customer type | Transient |
| Returning-guest status | False, encoded as 0 |
| Prior history | Zero previous cancellations; zero previous noncanceled bookings |

After submission, separate result cards display the ADR estimate and cancellation estimate. The submitted-values expander allows the displayed results to be traced to the input, and the results remain associated with that submission until the form is submitted again.

| Displayed output | Value |
| --- | --- |
| Predicted recorded ADR | **115.47** |
| Cancellation probability | **12.2%**, rounded by the interface |
| Frozen classification threshold | **0.20**, equivalent to 20% |
| Predicted cancellation label | **Not canceled (0)** |

The displayed cancellation probability is below the saved threshold, so label 0 is consistent with the classifier decision rule. ADR uses recorded rate units and is not total booking cost or a pricing recommendation. The cancellation result is a model estimate rather than a guaranteed outcome.

<a id="fig-35"></a>

![Figure 35. Actual submitted-booking result: predicted ADR 115.47 and cancellation probability 12.2%, classified as Not canceled at the frozen 0.20 threshold.](figures/application_booking_result.webp)

*Figure 35. Actual submitted-booking result: predicted ADR 115.47 and cancellation probability 12.2%, classified as Not canceled at the frozen 0.20 threshold.*

This example demonstrates successful inference for one booking, including unknown Children. It is not an additional test-set evaluation, a model-accuracy estimate, or evidence that every invalid-input/missing-artifact case has been exercised. Aggregate model performance remains the frozen evaluation reported in Sections 5 and 6.

<a id="sec-8-6"></a>
### 8.6 Model Integrity and Reliable Result Handling

The dashboard verifies trusted local model bundles and matching evidence before inference. SHA-256 checks protect artifact identity, while ordered-feature and policy/split checks prevent incompatible input configurations. Classification also checks its frozen configuration, class ordering, and decision threshold. Regression validation evidence is byte-sensitive and is preserved through the repository's `.gitattributes` rules.

JSON/CSV reads are cached using file metadata. Model resources are cached using signatures derived from the model, freeze record, selected validation evidence, and configuration hashes. Each submitted booking receives a fresh prediction; a reload control clears the model cache when required.

Output checks reject nonfinite ADR values and inconsistent probability/threshold/label combinations. Separate model error boundaries allow one estimate to remain available if the other model fails to load or predict. Concise errors and expandable diagnostics support troubleshooting without silently substituting a result.

Sources: [dashboard implementation](../app/dashboard.py), [application instructions](../app/README.md), [shared booking validator](../src/data/booking_input.py), and [input contract](../docs/booking_input.md). Figures 29–35 are original user-supplied captures of the running application.

<a id="sec-9"></a>
## 9. Final Leakage Audit and Scientific Limitations

| Risk | Implemented control | Remaining limitation |
| --- | --- | --- |
| Direct target/outcome leakage | Task feature policy excludes current outcomes, final status/date, and later change/assignment fields; schema guards reject extras | Availability of every retained value at original entry is not independently established |
| Cross-task outcome use | No IsCanceled input to regression; no recorded ADR or cancellation inputs to clustering | All-field duplicate metadata still contains outcomes |
| Duplicate leakage | Frozen outer split and group-aware training folds keep exact groups intact; IDs align by source index | Exact matches cannot identify all related bookings; differing outcomes produce different hashes |
| Learned preparation leakage | Fresh fold-specific pipelines fit imputation, categories, scaling, and PCA/LDA inside training folds | Mechanical fit-boundary checks do not establish historical feature timing |
| Hidden model holdouts | HGB early stopping is disabled; shared guards reject incompatible internal CV/calibration | New estimators require review of implicit splitting behavior |
| Threshold leakage | Threshold selected on validation and frozen at 0.20 before final test | Candidate/threshold reuse can overfit validation |
| Test-set tuning | Separate frozen final records; selected pipelines remain training-only fits | Random test measures the same source design, not chronological drift |
| Outcome-led clustering | No labels in clustering fit, scores, PCA, or candidate ranking | Training membership inherits cancellation-informed stratification/grouping |
| Clustering metric misuse | Fixed samples, explicit representation/population, size/convergence constraints, stability and profiles | Internal geometry and ARI do not validate business utility or true customer identities |
| Inference drift from training | Saved complete pipelines, ordered features, artifact/evidence hashes, frozen classifier rule | Hash integrity verifies byte identity, not scientific suitability or calibration |
| Evidence overwrite | Exclusive result writes and new directories for reruns; initial evidence preserved | Later documentation must continue to distinguish historical and current runs |

The retained prediction-point assumption, source snapshot, history cutoff, random rather than chronological evaluation, and exact rather than entity-level grouping are substantive scientific limits. They are not resolved by passing software tests.

Regression retains the ADR=5,400 validation observation, so RMSE is sensitive to the source tail. Classification retains the large default-threshold CV/validation gap and high false-alert count at the selected threshold. Clustering retains arbitrary labels, distance sensitivity, different stability methods, and the distinction between three analysis groups and two assignment groups.

Supporting methodological records are available in the [initial leakage audit](../reports/leakage_audit_m1.md) and [shared development-protocol audit](../reports/leakage_audit_m2.md). The controls summarized here cover the integrated workflow and the completed task experiments.

<a id="sec-10"></a>
## 10. Overall Results and Discussion

| Task / model | Population and representation | Main result | Practical interpretation |
| --- | --- | --- | --- |
| Regression / tuned Random Forest | 11,899 final-test bookings; original prepared inputs | MAE 11.5966, RMSE 19.1787, R² 0.7952 | Useful recorded-rate association under the source design; not a guaranteed future quote |
| Classification / tuned Random Forest | 11,899 final-test bookings; frozen threshold 0.20 | F1 0.6567, recall 0.8880, precision 0.5210, ROC-AUC 0.7237 | High cancellation detection accompanied by substantial false alerts |
| Clustering analysis / bounded Ward, K=3 | 5,000 training comparison bookings; 3,000-row silhouette sample | Silhouette 0.2416, DB 1.6187 | Stable descriptive hierarchy under the declared geometry and eligibility rules |
| Clustering assignment / bounded K-Means, K=2 | 55,532 training bookings; 3,000-row silhouette sample | Silhouette 0.2181, DB 2.0953 | Reusable broad booking assignment; different purpose/population from hierarchy analysis |

The strongest regression validation candidate is a nonlinear ensemble, while PCA does not improve the linear regression comparison. Classification benefits from examining the operating threshold rather than treating 0.50 as mandatory; nevertheless, the default-threshold CV/validation difference remains important. Neither reduction experiment justifies replacing the selected original-input classifier.

Clustering shows why a high raw silhouette can be misleading when a solution isolates extreme observations or tiny groups. Eligibility, stability, and source-unit profiles provide a more defensible analysis. The bounded geometry trades reduced extreme numeric influence against reduced influence of rare valid indicators. Its three-group analysis and two-group assignment should remain distinct in all demonstrations.

The complete workflow combines initial baselines, systematic comparisons, and integrated inference, but metrics from different populations cannot be treated as direct improvement percentages. In particular, the baseline clustering uses full-training fitting while the final algorithm comparison uses a 5,000-row sample and two representations. Supervised validation scores and final-test scores also describe different bookings and selection roles.

<a id="sec-11"></a>
## 11. Team Contributions

| Team Member | Detailed Responsibilities | Main Files and Modules |
| --- | --- | --- |
| Zeina Hany Saber Abdelghaffar Abdelmoneim | **Data pipeline and input validation:** load and validate the H2 source; maintain source-field types and missing-value semantics; produce EDA and data-quality reviews; identify duplicate groups and preserve source row IDs; prepare and maintain the frozen train/validation/test assignments; provide task-specific data subsets; validate new-booking fields, dates, and unknown Children values. | **Entire `src/data/` package:** `load.py`, `schema.py`, `validate.py`, `eda.py`, `review.py`, `review_m2.py`, `split.py`, `prepare.py`, and `booking_input.py`. |
| Michael Hany Shawky Habib Awad | **Shared model-preparation and search infrastructure:** define the active task-specific feature policies; build reusable numeric/categorical preprocessing for linear, distance, and tree models; implement preprocessing checks and original/PCA/LDA model pipelines; construct group-aware training cross-validation folds using the existing duplicate-group assignments; provide shared hyperparameter-search utilities and fold-level result records; guard against preprocessing, dimensionality-reduction, and training-fold leakage. | **`src/features/`:** `policy.py`; **`src/preprocessing/`:** `builders.py`, `checks.py`, `representations.py`; **`src/tuning/`:** `protocol.py`, `folds.py`, `search.py`, `checks.py`. |
| Paula Adel Harby Makari Bakheet | **ADR regression experiments and inference:** develop the Linear Regression baseline and fixed tree-model comparisons; evaluate and tune Linear Regression, Random Forest, and Histogram Gradient Boosting; compare original inputs with PCA; analyze residuals and the extreme ADR observation; select the model using validation MAE; record the frozen final-test metrics; save the complete regression pipeline and support new-booking ADR prediction. | **`src/regression/`:** `baseline.py`, `improve.py`, `milestone2.py`; corresponding regression comparison records, residual figures, final-test results, freeze metadata, and regression reports. |
| Youssef Gerges Ayad Klob | **Cancellation classification experiments and inference:** develop the Logistic Regression baseline; compare and tune Logistic Regression, Random Forest, and Histogram Gradient Boosting; evaluate original/PCA/LDA representations; select the candidate and probability threshold using validation data; report class-aware metrics, ranking metrics, and confusion matrices; record the frozen final-test evaluation; save the complete classifier with positive-class ordering and threshold metadata for inference. | **`src/classification/`:** `baseline.py`, `milestone2.py`; corresponding classification comparison records, threshold tables, ROC/precision-recall figures, final-test results, freeze metadata, and classification reports. |
| Aya Allah Mohamed Mahmoud Hassan | **Clustering analysis and reusable assignment:** develop the K-Means baseline; investigate cluster counts, hierarchy linkages, and initialization stability; compare K-Means, Agglomerative Clustering, and Gaussian Mixture Models under the shared and bounded representations; apply the declared eligibility and selection criteria; evaluate silhouette, Davies–Bouldin, and ARI; interpret source-unit profiles; produce PCA plots and dendrograms; provide the separate saved K-Means assignment pipeline and its verification. | **`src/clustering/`:** `baseline.py`, `check_preprocessing.py`, `kmeans_search.py`, `kmeans_stability.py`, `agglomerative_search.py`, `representation.py`, `complete.py`, `verify_complete.py`; corresponding clustering comparisons, profiles, figures, metadata, and reports. |
| Makarious Safa Malky Attia | **System integration, application, and documentation:** maintain shared command routing and the common result-record writer; integrate the six-page Streamlit dashboard with saved EDA/model evidence; connect the original frozen supervised pipelines to the shared booking validator; implement application caching, integrity/output checks, and separate model-error handling; coordinate integration checks and the booking demonstration; assemble the final report, application documentation, and reviewed submission materials. | **`main.py`; `src/evaluation/results.py`; `app/dashboard.py`; `app/assets/`;** application instructions, integration documentation, final-report figures, and report/submission assembly. |

<a id="sec-12"></a>
## 12. Conclusion

The project delivers a coherent end-to-end workflow from validated H2 data to task-specific experiments and reusable saved-model inference. It combines interpretable baselines, systematic model comparisons, controlled PCA/LDA studies, final supervised evaluation, clustering optimization and stability analysis, and a Streamlit interface.

The selected Random Forest models estimate recorded ADR and classify cancellation at a frozen threshold of 0.20. Bounded Ward clustering supplies a three-group descriptive analysis, while a separate bounded K-Means pipeline assigns new bookings to two groups. The report retains exact source identity, frozen splits, original member contributions, historical experiment provenance, and the limits of snapshot/random-split evidence. The resulting system is suitable for reproducible academic review and a local saved-model demonstration without claiming validated future-period business deployment.

<a id="sec-13"></a>
## 13. References

1. Antonio, N., de Almeida, A., and Nunes, L. (2019). *Hotel booking demand datasets*. Data in Brief, 22, 41–49. [DOI: 10.1016/j.dib.2018.11.126](https://doi.org/10.1016/j.dib.2018.11.126).
2. [Shared experimental protocol](../reports/development_protocol_m2.md): group-aware evaluation, preprocessing, tuning, and final-fit rules.
3. [Regression final-test record](../outputs/regression_m2/final_test.json).
4. [Classification final-test record](../outputs/classification_m2_youssef_20261206/final_test.json).
5. [Clustering experiment results](../outputs/clustering_m2/final_20261209/results.json): comparisons, stability, selection, and full-training assignment evidence.

Detailed source links remain beside the corresponding methods, tables, and figures throughout the report.
