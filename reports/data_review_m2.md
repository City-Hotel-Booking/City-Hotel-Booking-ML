# Milestone 2 data-quality review

Checked the H2 file against the frozen `m1-group-stratified-v1` split on
**4 December 2026**. Approvals are pending in the
[decision tracker](decisions.md#milestone-2-data-quality-review-on-4-december-2026).

## Source and data quality

H2 contains 79,330 bookings and 31 source fields. Its SHA-256 is
`6796f5b9b2b9e7281662b29730fc2880f8e614107d0d14d09be2ede1a6e605a4`.

| Finding | Interpretation and proposed treatment |
| --- | --- |
| `Children` is unknown in 4 records, including 1 training record. `Country` is unknown in 24 records. | Leave unknown `Children` missing for training-only median imputation. Keep `Country` out pending evidence of availability at booking entry. |
| `Agent` has 8,131 `NULL` values and `Company` has 75,641. | Treat `NULL` as not applicable. Both fields are outside the current feature policy. |
| Exact normalized grouping finds 25,902 excess records in 5,846 repeated groups. | Preserve rows and IDs. Without a reliable booking ID, matching fields cannot establish a recording error. Reuse the frozen groups for supervised folds. |
| Of 55,532 training weeks, 29,146 differ from ISO numbering. All match a Sunday-start week with January 1 in week 1. | Use the source week in examples. Confirm the PMS convention and year boundaries with Michael before deriving it. |

## ADR population for development

Counts use the 55,532 frozen training bookings.

| Condition | Training rows |
| --- | ---: |
| Finite recorded ADR | 55,532 |
| Zero ADR | 785 |
| Zero booked or stayed nights | 224 |
| Zero total guests with all three guest counts present | 100 |
| Canceled | 23,172 |
| Zero-night records with zero ADR | 224 |
| Zero-ADR records that are canceled | 53 |
| Zero-ADR records with zero total guests | 82 |
| Zero-night records with zero total guests | 46 |
| Union of zero ADR, zero nights and zero total guests | 803 |

The training maximum is 451.50. The H2 maximum of 5,400 is a validation case
documented in the Milestone 1 report. The paper defines ADR as lodging
transactions divided by staying nights. The recorded values alone cannot
explain a zero-night rate or an outlier.

For Paula and Michael to review, keep every finite recorded ADR in the
primary population, including zeros, cancellations and the documented
extreme. For any sensitivity analysis, fix the business rule before comparing
models and report exclusions and overlaps within the existing split.

| Candidate training population | Retained | Excluded from finite ADR | Retained cancellations |
| --- | ---: | ---: | ---: |
| All finite recorded ADR | 55,532 | 0 | 23,172 |
| Positive ADR | 54,747 | 785 | 23,119 |
| Positive booked or stayed nights | 55,308 | 224 | 23,157 |
| Noncanceled bookings | 32,360 | 23,172 | 0 |
| Noncanceled with positive ADR and positive nights | 31,628 | 23,904 | 0 |

Requiring positive ADR excludes 561 more bookings than requiring positive
nights. Those bookings have a zero rate and at least one recorded night.
Excluding cancellations removes about 42% of training bookings and depends on
an outcome unavailable at booking entry.

## Booking-time interpretation and prior history

H2 uses a day-before-arrival reference and booking change logs where
available. The project's booking-entry assumption needs evidence that the
initial values were available. [Dataset paper, sections 1–2 and Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/)

| Evidence | Proposed treatment and reviewers |
| --- | --- |
| The arrival fields, `LeadTime`, guest counts, `Meal` and `ReservedRoomType` use booking and change-log records. The paper notes amendments to arrival, guests, nights, room and meal. | Use initial PMS values in live requests. Describe H2 results as snapshot performance while Paula, Youssef, Aya and Michael verify booking-time availability. |
| `MarketSegment`, `DistributionChannel` and `CustomerType` also use booking and change-log records. The assignment time is unclear. | Document the source and timing of these values before claiming booking-entry performance. |
| `IsRepeatedGuest` uses customer profile creation time. The history counts use earlier bookings. H2 cannot show when each earlier outcome became known. | Use outcomes known at entry. Paula, Youssef and Michael review the supervised cutoff. Aya and Michael review the repeated-guest flag separately for clustering, which excludes the two history counts. |
| `DepositType` uses transactions up to arrival or cancellation. Assigned room, booking changes, waiting time and final status can reflect later events. | Keep these fields out of booking-entry inputs and recorded `ADR` out of cancellation and clustering inputs. |
| M1 clustering excludes outcome columns from its inputs. Its training subset comes from a split stratified on cancellation. | Document that sampling for M1. Aya and Michael review an outcome-independent population before M2 optimization. |

Training includes 1,328 repeated-guest rows and 5,571 rows with at least one
positive history count. `PreviousCancellations` is positive in 4,875 rows and
`PreviousBookingsNotCanceled` in 958, with overlap. These counts give no
outcome timestamps. Define any comparison that omits unverified fields before
evaluation and record the policy and reruns in the tracker.

## Material for the final report and demonstration

| Material | Interpretation to carry forward |
| --- | --- |
| [Missing values](../outputs/eda/figures/missing_values.png) | Distinguish unknown values from not-applicable categories. Explain training-fold imputation for `Children`. |
| [ADR distribution](../outputs/eda/figures/adr_distribution.png) | The plot zooms to the source 99th percentile. The population keeps the tail, where rare high values affect RMSE more than MAE. |
| [Cancellation balance](../outputs/eda/figures/cancellation_balance.png) | H2 has 33,102 canceled bookings (41.73%) and 46,228 noncanceled bookings. Report recall, precision, F1 and a ranking metric alongside accuracy. |
| [Monthly arrivals](../outputs/eda/figures/arrivals_by_month.png) | The first and last years are partial. The random split cannot establish future-period performance. |
| [Booking demonstration](../docs/booking_input.md#demonstration-payload) | Use one payload for both tasks with the final fitted artifacts. Show missing `Children`, a field error and the saved cancellation threshold. |

## Reproduction

From the project root, `python main.py validate` and `python main.py analyze`
rebuild source checks and EDA. To keep a separate copy for comparison, set
`paths.data_outputs`, `paths.eda_outputs` and `paths.reports` in a scratch config.

```powershell
python -m src.data.review_m2
python -m pytest -q tests/test_data_review_m2.py tests/test_booking_input.py
```

The review command writes [training counts](../outputs/data/m2_training_review.json).
Use `--output` for a separate copy. The tests also check temporary pipeline
reloads for both tasks.
