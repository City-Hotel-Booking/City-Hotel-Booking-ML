# M2 shared supervised development protocol

Owner: Michael (Member 2). Version: `m2-group-cv-v1`. Date: 4 December 2026.
This is the implemented shared contract for owner review/adoption. It does
not claim scientific approval by other members or completion of their searches.

## Source, population and unresolved assumptions

- H2 only, unchanged source bytes and zero-based source row IDs.
- Preserve `m1-group-stratified-v1` and `m1-draft-1`, including the reserved
  supervised test membership. Preserve M1 reports, results and figures.
- Regression: all finite recorded ADR inside the frozen training subset.
  No zero-rate, cancellation, zero-night or extreme-rate deletion or clipping.
- Classification: all training rows with valid binary labels; invalid labels
  stop the run. Positive class is `IsCanceled=1`.
- Zeina's merged review and validator supply evidence/input semantics, not
  named approval of the open population, feature-timing or history decisions.
  See [decisions](decisions.md) and [data review](data_review_m2.md).
- H2 results measure the published snapshot under provisional booking-entry
  assumptions. They do not prove original PMS values or future-period accuracy.

## Common folds and validation role

| Task | Training CV | Primary scorer | Reporting direction |
| --- | --- | --- | --- |
| Regression | 5-fold `GroupKFold`, shuffle, seed 42 | `neg_mean_absolute_error` | Report positive MAE; lower is better |
| Classification | 5-fold `StratifiedGroupKFold`, shuffle, seed 42 | `f1` (positive class 1) | Higher is better |

Folds are created inside training only. Classification attempts class balance
subject to indivisible groups; both classes are required on both sides of
every fold. Regression does not stratify continuous ADR as class labels.
Comparisons within a task reuse identical row membership and fold settings.
The two tasks need not use identical fold assignments.

Search ranks the arithmetic mean of per-fold scores (and records their
standard deviation), not a pooled out-of-fold metric. Classification uses
the mean of binary positive-class F1 across folds, not macro-F1 across classes.
Group sizes can make fold row counts unequal; all candidates in a task reuse
the same assignments so this aggregation rule is consistent.

Duplicate IDs reuse the exact M1 raw-token trim/blank/NULL hashing rule over
all 31 fields. Row IDs and group IDs remain outside model inputs. Groups are
joined by source ID after finite-target filtering, never by accidental row
position. Outer group containment, ordered alignment, complete held-out
coverage and deterministic fold fingerprints are checked.

The source reader reads all rows for identity/group membership, including
outcome fields used by the frozen group rule. Learned processing and models
use training rows only. This grouping does not identify all related bookings
or feature-identical records with different source outcomes.

Use training CV for hyperparameter searches. Use the frozen validation set
for a predeclared, limited comparison of fixed baseline/tuned candidates and
representations. Record every comparison; repeated validation-guided changes
can overfit development data. Search CV scores selected the parameters and
are not unbiased estimates of the final deployed model's performance.

## Pipelines and representations

Every candidate/fold gets a cloned pipeline: input-schema guard, fresh shared
preprocessor, optional bounded densification, optional PCA/LDA, estimator.
All imputation, categories, scaling and reduction fit inside the training
fold. Held-out rows only use `transform`/`predict`.

- Original inputs mean the original **prepared** representation.
- PCA defaults to a training-fitted 95% variance rule with full SVD. Owners
  may declare/search other feasible component choices. Record variance and
  component counts; these can differ across folds as categories differ.
- LDA is classification-only, uses only training-fold labels, and uses
  `solver='svd', n_components=1` for this binary task.
- Keep the same population, folds and preceding preprocessing/model family
  for an isolated original/PCA/LDA comparison. If each representation is
  separately tuned, declare equal budgets and report that as a tuned-pipeline
  comparison, not the effect of PCA alone.
- The densifier checks the float64 matrix allocation against 256 MiB by
  default. This is not a whole-process RAM guarantee. No silent sampling or
  automatic replacement of PCA with TruncatedSVD is performed.

## Search contract and timing

Owners choose at least three families per supervised task and supply search
spaces. `run_search` supports exhaustive grid and seeded randomized candidate
selection, with an explicit default cap of 100 configurations. A tuned run
needs at least two distinct configurations. A baseline has one fixed setting.
These constraints prevent relabeling a single parameter change as tuning.

Search parameters use `model__...` or declared reducer settings. Shared
processing steps cannot be replaced through the search. Seeds and worker
counts are protocol settings, not search dimensions. Internal estimator CV,
early-stopping holdouts and SVC's internal probability calibration are rejected
because their splits do not preserve the supplied groups. HGB owners must
pass `early_stopping=False`. Review additional libraries/estimators before use.

Search uses one worker, one pre-dispatched job, a single-job joblib context
and one BLAS/OpenMP thread. Estimator jobs must be None/default or one.
`error_score='raise'` prevents failed candidates becoming invented zeros.
The returned best pipeline is refitted on eligible training only.

Records retain the common result fields and include actual environment,
revision/dirty state, population, full search space, sampled trials,
per-fold scores, mean/std/rank, best settings, representation and fold digest.
`train_seconds` is best pipeline refit time; `search_seconds` includes CV and
that refit. Neither is interchangeable with M1 K-Means-only fitting time.
Use a new run path; previous evidence is not overwritten.

Classification CV uses the estimator's default `predict` decision rule.
It does not tune a threshold or assume every classifier uses a probability
threshold of 0.5. Record class ordering and the positive class. Youssef owns
any later probability calibration/class weighting/resampling/threshold choice
on development data. Resampling, if introduced, must occur within training
folds and requires a reviewed compatible pipeline/dependency change.

## Owner deliverables

- Paula: three baseline/tuned pairs; MAE/RMSE/R2, timing and interpretation;
  at least one model with/without PCA; final regression selection/pipeline.
- Youssef: three baseline/tuned pairs; class-aware and ranking metrics;
  original/PCA/LDA comparison; final classifier, class order and threshold.
- Aya: three initial/optimized clustering algorithms with unsupervised
  selection, profiles and metric/sampling policy. This supervised utility
  does not tune clustering using outcomes.
- Zeina/Makarious: reuse `validate_booking_input` and the saved pipeline;
  no second inconsistent input-cleaning implementation.
- Michael: folds, reusable pipeline/search support, integrity evidence and
  audit; these support files do not transfer model-owner implementation.

## Final selection and fit gate

Before final supervised evaluation, owners record/freeze the selected model
list, population/features, preprocessing, representation, hyperparameters,
classification decision/threshold and selection criterion. Record the code,
environment, artifact metadata and exact commands. Default final fit for this
version is **training only**. A reviewed train+validation refit needs an
explicit protocol update before fitting; never fit on test.

Task owners then evaluate the predeclared frozen candidates on test, save
test evidence separately and do not tune/select from test scores. They save
the exact full pipeline used for inference and verify reload consistency.
No final-selection approval, final test score or deployed model is claimed
by the Member 2 preparation verification.

## Clustering population limitation

Preserve M1's training-only reference. Its membership was cancellation-
stratified, so sampling was outcome-informed even though clustering received
no labels. Zeina/Aya/Michael must record any outcome-independent M2 population
proposal and agree its relationship to reserved supervised test rows before
optimization. Do not fit clustering/PCA on test during development or silently
change frozen assignments. No population change is introduced by this PR.
