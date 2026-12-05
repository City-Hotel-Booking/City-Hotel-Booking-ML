# M2 leakage audit: shared development foundation

Owner: Michael, Member 2. Date: 4 December 2026.

This audit covers the implemented shared protocol/CV/search/representation
support on main after Zeina's PR #12. It extends, rather than replaces, the
[M1 audit](leakage_audit_m1.md). It is a living final-workflow audit: owner
experiments, selection freezes, final evaluation and release evidence must
be appended when those actions actually occur. No final test performance or
scientific approval by other members is asserted here.

## Data and feature evidence

Zeina's [M2 review](data_review_m2.md), [input contract](../docs/booking_input.md)
and training counts are integrated. Her review confirms the source identity,
unknown/not-applicable semantics, training ADR overlaps and the published
week-number convention. The prediction point, mutable initial values, prior
history cutoff, ADR population and clustering sampling decisions remain open
in [decisions](decisions.md). A code merge does not supply missing timestamps.

The active policy remains 16 regression, 16 classification and 11 clustering
inputs. Targets/final-status/later-change fields remain excluded. Recorded
ADR stays out of cancellation and clustering inputs. No task population,
source byte, source ordering or frozen assignment is changed by this work.

## Controls and remaining limitations

| Stage/risk | Implemented control and evidence | Remaining limit/owner action |
| --- | --- | --- |
| Source identity and row alignment | `get_duplicate_groups` checks source SHA and manifest, returns source-indexed M1 hashes; `load_training_data` requests `train` only and aligns after finite-ADR filtering | No booking/customer ID; exact hashes cannot identify every related booking |
| Outcome-dependent grouping | M1 all-31-field grouping is reused solely as splitter metadata; schema guard and feature policy keep IDs/outcomes outside X | Hash definition itself includes outcomes and may separate otherwise similar inputs; disclose rather than claim independence |
| Duplicate overlap across outer subsets | Group membership joined by source ID; crossings fail before CV | Related bookings that do not match exactly may remain unidentified |
| Duplicate overlap inside CV | Checked `GroupKFold`/`StratifiedGroupKFold`; complete held-out coverage and group containment; fold fingerprints | Random grouped folds do not measure chronological drift |
| Learned preprocessing | Fresh cloned pipeline per candidate/fold; tests capture ColumnTransformer fit row IDs; held-out categories/statistics never learned | Passing mechanical tests does not prove booking-entry availability |
| PCA | Reducer inside the same fold pipeline; dense budget and variance/components recorded | Variance retention is not predictive utility; owners execute fair with/without comparisons |
| Classification LDA | Binary-label guard, `svd`, at most one component; tests compare class means learned on training only | Uses labels legitimately for training; any use of held-out labels would invalidate the experiment |
| Hidden estimator validation | Internal CV/early-stopping holdouts and SVC probability CV rejected, including exposed nested parameters | New estimators/libraries need owner review for other implicit validation mechanisms |
| Tuning and scorer selection | Declared spaces, seeded candidate sampling, explicit group folds, primary scorer and trial scores recorded | Search CV scores are selection-biased development estimates; validation/final evaluation remain necessary |
| Resampling/calibration/thresholds | Not introduced; default estimator predict rule is recorded, no fabricated universal threshold | Youssef owns development-only selection; fit any learned resampling/calibration inside a group-safe design |
| Result identity and preservation | Common writer retains required fields; new-run writes use exclusive creation; revision/environment/fold digest recorded | Owners must use unique run paths and report failures and all selected model families |
| Validation reuse | Shared search never requests/scores validation; protocol defines its development comparison role | Owners must record repeated changes and avoid score-driven population/feature changes |
| Final supervised test | Shared tools load only training for learned processing; checks report `test_set_evaluated=false` | Owners must freeze choices and final-fit protocol before evaluating test |
| Inference | Serializable complete pipelines; tests verify prediction/probability reload consistency and reuse Zeina's payload semantics | Selected artifacts, threshold metadata and app integration remain with model owners/Makarious |
| Clustering | M1 training-only reference preserved; no outcome-based optimization added | Zeina/Aya/Michael must agree/document M2 population before optimization; avoid reserved test development fits |

## Final evaluation checklist for owner handoff

- Record actual reviewers/dates for scientific choices; retain unsupported
  snapshot/initial-history assumptions as limitations.
- Freeze model list, population/feature policy, preprocessing, representation,
  hyperparameters, classifier decision rule/threshold and selection criterion.
- Record final-fit rows. Protocol v1 uses training only. Any train+validation
  refit needs a prior documented protocol change; never fit on test.
- Evaluate the frozen list without selecting parameters/thresholds from test
  scores. Save final test records separately from development evidence.
- Save the exact preprocessing/reduction/model pipeline used for reported
  inference, plus environment, revision, feature/class order and threshold.
- Check load/predict after restart with valid, missing and invalid booking
  requests, and missing/incompatible artifact handling.
- Preserve M1 evidence; keep fitted artifacts local for the demo and outside
  the submitted ZIP. Makarious assembles the final report/application/release.

## Verification evidence

Focused tests cover source/group containment, alignment, deterministic folds,
fold-fit row boundaries, reducer training state, unseen values, schema guards,
dense allocation failure, hidden-CV rejection, search provenance and save/load.
The reproducible real-H2 check is `python -B -m src.tuning.checks`.

[verification.json](../outputs/evaluation_m2/verification.json) and
[fold_manifest.csv](../outputs/evaluation_m2/fold_manifest.csv) record the
passing real-H2 training-fold checks on clean code revision `103634f`.
All 25 fold/representation combinations passed, with no estimator fitting,
validation scoring or final-test evaluation. The shared Python 3.13.6 pins
matched, and source/outer assignment hashes stayed unchanged. These are
preparation results, not model-comparison results. Full execution receipts
are in [the Member 2 M2 handoff](handoff_member2_m2.md).
