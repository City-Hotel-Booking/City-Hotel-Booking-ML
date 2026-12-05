# Shared experiment decisions

Status: **Draft, awaiting scientific approval**. Updated **4 December 2026**.
The booking-time feature policy is m1-draft-1. Proposed settings are recorded
in config.yaml; they are not evidence that the team has approved or run them.
Record the reviewers and approval date here before calling a decision final.
Change the policy or split version and rerun affected experiments when a rule changes.

| Decision | Chosen option or current recommendation | Reason | Alternatives considered | Open concerns | Version | Date |
| --- | --- | --- | --- | --- | --- | --- |
| Prediction/analysis point | **Provisional:** when a booking first enters the PMS, for all three tasks. | Gives a concrete rule for checking when each input exists. | Before arrival; after check-in; retrospective clustering. | H2 is a later snapshot, so some recorded values may have changed after entry. Team approval needed. | m1-draft-1 | 2026-10-27 |
| ADR regression population | **Open:** examine all rows with a usable ADR target and document exclusions before training. | Canceled, zero-night, zero-ADR, and extreme-rate rows can have different meanings. | Drop all canceled or zero-rate rows; cap or remove outliers. | Training-only evidence below; Members 1, 2, and 3 must agree on the target population. | pending | 2026-10-27 |
| Import cleaning | **Implemented, pending review:** trim outer whitespace; treat blank/NA/N/A/NAN as unknown; preserve `Agent`/`Company` `NULL` as not applicable in modeling. Keep source row positions. | Member 1 found 4 unknown `Children`, 24 unknown `Country`, 8,131 not-applicable `Agent`, and 75,641 not-applicable `Company`. | Replace all NULL with missing; assume missing Children means zero. | The frozen split still groups after trim/blank/NULL normalization; its group definition must be reviewed before changing. No row removals are approved. | m1-draft-1 | 2026-10-29 |
| Duplicate policy | **Requested:** keep all rows; group identical records on all 31 normalized source fields for splitting. | An identical record may still be a distinct booking, but duplicates across splits can inflate validation scores. | Delete duplicates; split rows independently. | Without a booking ID, exact matching cannot find every repeated real booking. Record the group definition. | m1-draft-1 | 2026-10-27 |
| Supervised split | **Implemented, pending team approval:** seed 42, approximately 70/15/15, stratified by IsCanceled and kept intact by duplicate group. | Shares one reproducible assignment across regression and classification while limiting duplicate leakage. | Chronological arrival-date holdout; ordinary stratified random split. | Exact ratios can shift with indivisible groups. A random split does not measure 2015-2017 time drift; report this limitation. | m1-group-stratified-v1 | 2026-10-27 |
| Task feature lists | **Provisional:** use only columns marked use in src/features/policy.py; keep disputed columns out. | A column is eligible only when its value is available at the selected point. | Use every non-target column; add conditional fields without an audit. | Members 1 and 3-5 must review the timing and meaning of each disputed field. | m1-draft-1 | 2026-10-27 |
| Shared preprocessing | **Implemented, pending team approval:** fresh unfitted ColumnTransformer per task; numeric parsing and training-fold median imputation; scaling for linear/distance models, unscaled tree option; `log1p` on nonnegative LeadTime for scaled models; categorical missing marker and one-hot with unknown-category ignore. Clustering has dense scaled output. | Member 1 reports LeadTime skew 1.39; learned statistics/categories must come from training folds. Real H2 checks pass for train-only fitting and unseen categories. | Pre-fit on all rows; treat Agent/Company IDs as numbers; drop missing rows. | Agent/Company/Country remain excluded by the active policy; rare-category one-hot is dormant. Model owners must record `model_family` and preprocessing settings. | m1-draft-1 | 2026-10-29 |
| ADR and cancellation cross-use | **Provisional:** IsCanceled is excluded from ADR inputs; recorded ADR is held out of cancellation inputs. | Cancellation is a later outcome; recorded ADR may differ from the initial quote. | Use recorded ADR as an initial price proxy. | ADR could be allowed for cancellation only if a same-meaning booking-time quote is verified. | m1-draft-1 | 2026-10-27 |
| High-cardinality fields | **Open:** Agent, Company, and Country stay out until timing, missing semantics, and encoding are agreed. | They can have many levels and missing values may mean different things. | One-hot with rare-category grouping; ordinal encoding; training-fold target encoding. | Any learned encoding must fit within training folds. Target encoding needs extra care against leakage. | pending | 2026-10-27 |
| Clustering population and purpose | **Open:** propose booking-time segments without outcome or final-status labels. | Clusters should reflect booking attributes rather than known answers. | Retrospective customer segmentation; risk-led segmentation. | Agree whether canceled bookings and prior-outcome history are in scope. Do not use outcome labels for parameter choice. | pending | 2026-10-27 |
| Final supervised test set | **Requested:** freeze test membership and reserve model evaluation for Milestone 2. | Prevents tuning or feature choices based on final performance. | Repeatedly check test scores during Milestone 1. | Split metadata will include one-time aggregate class balance for integrity checking; it must not guide model selection. | m1-group-stratified-v1 | 2026-10-27 |
| Baseline algorithms | **Open:** Members 3-5 choose one untuned model or algorithm each after shared decisions. | Baselines need the agreed population, features, and preprocessing. | Pick models before the data policy is settled. | Record settings, validation results, and exact commands once implemented. | pending | 2026-10-27 |

## Approval record

- Team reviewers: **pending**.
- Approval date: **pending**.
- Source data quality counts: **Member 1's full-source evidence is recorded below**;
  treatments and prediction-time assumptions still await scientific approval.
- A change to prediction time, ADR population, split policy, or active columns
  requires a new version and rerun of affected experiments.

## Observed split evidence

The team-confirmed H2 source was run locally on 27 October 2026. Its raw-file
SHA-256 is 6796f5b9b2b9e7281662b29730fc2880f8e614107d0d14d09be2ede1a6e605a4.
The generated manifest has 79,330 unique zero-based row IDs and only the
row_id and split columns. The assignments are 55,532 train, 11,899 validation,
and 11,899 test. The canceled-class share is 0.4172729237 in train and
0.4172619548 in each of validation and test. There are 5,846 groups of
identical normalized source rows; an independent hash check found zero groups
spanning splits. These figures describe the current draft split, not team
approval or final test performance. The machine-readable evidence is in
outputs/data/split_metadata.json and outputs/data/split_manifest.csv.

## Training-only ADR population evidence

Using the frozen manifest to select only the 55,532 training rows from the
confirmed local H2 file, all ADR entries parse numerically. There are 785
zero-ADR rows, zero negative-ADR rows, 224 zero-night rows, and 23,172 canceled
rows. Fifty-three rows are both zero-ADR and canceled, so these groups must
not be added as disjoint counts. No records were removed. Members 1, 2, and 3
must decide whether any of these groups belong in the regression target
population before Member 3's baseline is accepted.

## Member 1 evidence reconciled on 29 October 2026

These are **full-source descriptions**, distinct from the training-only counts
above. The source has 79,330 rows, 31 official columns, no blocking validation
issues, and SHA-256 `6796f5b9b2b9e7281662b29730fc2880f8e614107d0d14d09be2ede1a6e605a4`.
Member 1 reports 25,902 excess identical rows in 5,846 groups (31,748 group
members); the split keeps every group intact. There are 331 zero-night rows,
1,208 zero-ADR rows, 167 complete zero-guest rows, and 1,238 distinct rows in
their union. All 331 zero-night rows have zero ADR. ADR ranges from 0 to 5,400;
the next-highest rate is 510. The 786 values above the *source-wide* 99th
percentile of 228 are descriptive only; do not use that percentile as a fitted
clipping threshold. The 4 missing Children and 24 missing Country entries are
unknown; 8,131 Agent and 75,641 Company NULL entries mean not applicable.
All figures come from `outputs/data/validation.json`, `outputs/data/review.json`,
`outputs/data/schema.csv`, and `reports/data_review.md`; overlap details are in
`outputs/eda/tables/review_flag_overlaps.csv`.

Member 1's `read_dataset` supplies raw tokens for the split and a separate
normalized analysis view. The split now uses its raw-token loader but retains
the frozen trim/blank/NULL group rule. Regenerating the manifest gave an
identical `row_id` and `split` table. The shared feature lists remain 16 ADR,
16 cancellation, and 11 clustering inputs, so `feature_policy_version` stays
`m1-draft-1`. A change to active columns requires a new feature-policy version;
a change to group definition, source identity/order, seed, ratios, or assignment
requires a reviewed split-version change. Task-specific row exclusions stay
within each frozen split and need a documented population rule.

## Historical response requests recorded on 29 October

The dates below are proposed team response dates, not recorded approvals.
If a response is late, use the stated **provisional** default for development
and mark the result provisional; do not silently call a decision approved.

| Decision | Member 2 recommendation | Approvers | Status | Proposed response date | Provisional default if unanswered |
| --- | --- | --- | --- | --- | --- |
| Prediction point and mutable fields | Predict at initial PMS entry; keep later and disputed fields out until initial-value evidence exists. | Zeina, Paula, Youssef, Aya, Michael | Open | 2026-10-31 | Keep `m1-draft-1` active lists; label all baselines provisional. |
| ADR target population | Agree meaning of ADR; inspect zero nights, zero ADR, cancellation and row 8455 before any exclusions. | Zeina, Paula, Michael | Open | 2026-10-31 | Train a clearly labeled provisional baseline on all rows with finite ADR within each frozen split; no silent deletions or clipping. |
| Agent/Company and NA normalization | Preserve not-applicable NULL in modeling; retain frozen grouping until group-hash impact is reviewed. | Zeina, Michael | Open | 2026-11-01 | Keep Agent/Company excluded and the existing manifest unchanged. |
| Duplicate interpretation and split | Keep all records and existing grouped, stratified assignment; document temporal-drift limitation. | Zeina, Michael, Paula, Youssef | Open | 2026-11-01 | Keep the frozen `m1-group-stratified-v1` manifest. |
| Clustering purpose/population | Use booking-time segments on training rows; exclude outcome and final-status fields. | Aya, Michael | Open | 2026-11-02 | Use the current 11-input policy and all training rows; mark cluster meaning provisional. |
| Baseline choices and result schema | Owners select one untuned method each; record data and policy versions and validation results. | Paula, Youssef, Aya, Makarious | Open | 2026-11-03 | Do not invent a model or metric; report the missing baseline explicitly. |

Approval record: reviewer names, decision, date, and resulting version are
**pending**. Record them here when the owners respond.

## Milestone 1 execution and approval status on 4 November 2026

The table above records requests made before the model owners ran their
experiments. The table below records what the merged code and saved results
actually used. **Default used** means an experiment ran under a documented
starting assumption; it does not mean the scientific decision was approved.
No named scientific approval and date were found in this tracker or the merged
task reports. Pull-request merges establish code integration, not approval of
the prediction-time or population assumptions.

| Decision | M1 status and actual use | Scientific approver/date | Evidence |
| --- | --- | --- | --- |
| Prediction/analysis point | **Default used; approval open.** All three result records say `at_booking_entry`. | NOT FOUND | `outputs/{regression,classification,clustering}/metrics.json`; `config.yaml` decisions |
| ADR regression population | **Default used; approval open.** The baseline retained all 55,532 training and 11,899 validation rows with finite ADR; no row was excluded or clipped. | NOT FOUND; Zeina, Paula and Michael still need to decide the business meaning. | `outputs/regression/metrics.json` population; `src/regression/baseline.py:304-308` |
| Import cleaning and missing semantics | **Default used; approval open.** The shared builder preserves `Agent`/`Company` `NULL` as a categorical not-applicable value; both IDs remain inactive features. | NOT FOUND; Zeina and Michael to confirm. | `src/preprocessing/builders.py:33-55`; `src/features/policy.py` |
| Duplicate policy | **Default used; approval open.** Keep all records and group identical normalized source rows when assigning splits. | NOT FOUND; Zeina, Paula, Youssef and Michael to confirm. | `outputs/data/split_metadata.json`; `outputs/data/preprocessing_checks.json` |
| Supervised split | **Default used; approval open.** Seed 42; 55,532/11,899/11,899 row assignments; zero duplicate groups cross subsets. | NOT FOUND; same reviewers as duplicate policy. | `outputs/data/split_metadata.json`; `outputs/data/preprocessing_checks.json` |
| Task feature lists | **Default used; approval open.** Result records use the current 16/16/11 policy columns exactly. Disputed columns remain inactive. | NOT FOUND; Zeina and Members 3-5 to confirm timing. | `src/features/policy.py`; task `metrics.json` feature lists |
| Shared preprocessing | **Default used; approval open.** All three task runners call `build_preprocessor`; supervised models fit it inside a pipeline on training rows. | NOT FOUND; model owners and Michael to review. | `src/regression/baseline.py:311-318`; `src/classification/baseline.py:350-364`; `src/clustering/baseline.py:97-106` |
| ADR and cancellation cross-use | **Default used; approval open.** `IsCanceled` is not an ADR feature; recorded ADR is not a classification or clustering feature. | NOT FOUND; Paula, Youssef, Aya and Michael to confirm. | `src/features/policy.py`; task `metrics.json` feature lists |
| High-cardinality fields | **Open; excluded.** `Agent`, `Company` and `Country` are not active inputs. | NOT FOUND; Zeina and model owners to review if proposed later. | `src/features/policy.py`; task `metrics.json` feature lists |
| Clustering purpose/population | **Default used; approval open.** The untuned K-Means baseline fits all 55,532 frozen training rows without an outcome input. | NOT FOUND; Aya and Michael to confirm. | `src/clustering/baseline.py:77-113`; `outputs/clustering/metrics.json` |
| Final supervised test | **Implemented as reserved for M1.** Regression and classification runners request only training and validation. Both result records explicitly state `test_set_evaluated: false`. | No named scientific approval recorded; preserve this rule for M2. | `src/regression/baseline.py:294-321`; `src/classification/baseline.py:317-377`; task `metrics.json` |
| Baseline algorithms/result schema | **Default used; approval open.** Linear Regression, Logistic Regression and K-Means ran and saved the common result fields. `config.yaml` still has `baselines: null`, so the selections are recorded in each result, not the shared configuration. | NOT FOUND; Paula, Youssef, Aya and Makarious to confirm. | `outputs/{regression,classification,clustering}/metrics.json`; `config.yaml:49-52` |

The identifiers for **these unchanged M1 experiments** are
`split_version=m1-group-stratified-v1` and
`feature_policy_version=m1-draft-1`. Their source SHA-256 is
`6796f5b9b2b9e7281662b29730fc2880f8e614107d0d14d09be2ede1a6e605a4`.
This update records the use of existing policies; it does not change the
manifest, feature lists or preprocessing and therefore does not increment
either version. Any later scientific decision that changes them needs a new
version and rerun of affected experiments.

## Milestone 2 data-quality review on 4 December 2026

The H2 checksum matches the frozen split. The validator and demo use
`m1-draft-1`. The [data-quality review](data_review_m2.md) uses
`m1-group-stratified-v1`. All proposals below are pending approval.
[Training counts](../outputs/data/m2_training_review.json)

| Decision to approve | Proposed choice and supporting evidence | Reviewers |
| --- | --- | --- |
| ADR target and population | Predict recorded ADR from all finite values, including zero rates, zero-night bookings, cancellations and extreme rates. Fix any alternative rule and its business rationale before evaluation. | Zeina, Paula, Michael |
| Prediction time and fields | Use initial booking entry and describe H2 results as snapshot performance. Verify mutable fields and agree on any changes before comparing models. | Zeina, Paula, Youssef, Aya, Michael |
| History cutoff | Count outcomes known at booking entry. Verify the repeated-guest profile rule separately. Decide how to handle H2 history fields whose timing cannot be verified. | Zeina, Paula, Youssef and Michael for supervised inputs. Aya and Michael for `IsRepeatedGuest` in clustering. |
| Missing values and inactive identifiers | Keep unknown `Children` distinct from zero and fit imputation on training rows. Keep `Country`, `Agent` and `Company` inactive. Treat `Agent` and `Company` `NULL` as not applicable in the review. | Zeina, Michael and task owners for any feature changes |
| Duplicates and the split | Preserve source rows and frozen assignments. Reuse duplicate groups for supervised folds. Report approved exclusions within the existing subsets and retain source row IDs. | Zeina, Michael, Paula, Youssef |
| Clustering population | Keep the outcome-stratified M1 reference. Agree on an outcome-independent population and document sampling before M2 optimization. | Zeina, Aya, Michael |
| Application inputs and week numbering | Use the shared validator and fitted artifact. Keep `Children` optional and supply the H2 week. Confirm the PMS convention and year boundaries before deriving it. | Zeina, Makarious, Michael, Paula and Youssef |

Record each decision, reviewer, approval date and supporting evidence here.
Include any affected policy or split version and required reruns.

## Member 2 shared development implementation on 4 December 2026

Michael implements technical defaults in `config.yaml:evaluation` and
`development_protocol_m2.md`: protocol `m2-group-cv-v1`, five training-only
group folds, seed 42, regression MAE scoring and positive-class classification
F1, serial bounded searches, fold-fitted original/PCA/LDA pipelines and
training-only final-fit default. These are explicit defaults for owner
review/adoption; no other member's scientific approval is invented here.

The existing source, outer membership, feature policy and all-finite-ADR
population are retained. New duplicate IDs reuse the frozen raw-token hash
rule, including its documented limitations. No disputed input, clipping,
resampling, threshold optimization, model-family winner or clustering
population change is introduced. All scientific proposals in the data-quality
table above remain pending until actual reviewers/date/evidence are recorded.

Paula and Youssef own model/search spaces and representation comparisons.
Their later final-selection freeze must identify the final-fit protocol,
feature/population settings and classifier threshold before test evaluation.
Aya's M2 population choice remains to be coordinated; the outcome-stratified
M1 reference and reserved supervised test membership remain unchanged.
