# Milestone 2: booking clustering

Owner: Aya, Member 5. Experiment date: 9 December 2026.
This report covers Task C: clustering hotel bookings, comparing three
algorithms and providing a saved model for new-booking assignment.

## Results and selected models

The bounded representation produces more usable booking groups than the
unchanged distance representation in this comparison. On the fixed 5,000-row
training sample, Ward hierarchical clustering with three groups has the
highest silhouette among the eligible optimized candidates passing the
stability preference. Its silhouette is **0.241632**, Davies-Bouldin is
**1.618698**, and mean hierarchy subsampling ARI is **0.910749**.

The analysis winner has no native method to assign a new booking. The separate
assignment model is bounded K-Means with two groups: silhouette **0.221048**,
DB **1.854206**, and initialization ARI **0.927087** on the comparison sample.
The saved K-Means pipeline is refitted on all **55,532 training bookings**.
The hierarchy describes the sampled bookings; K-Means assigns new bookings.

The groups overlap and need further evaluation before business use. Because
there are no known correct cluster labels, evaluation uses internal scores
and stability rather than classification accuracy.

## Source, population and leakage audit

The unchanged City Hotel H2 contains 79,330 rows and 31 source columns.
SHA-256: `6796f5b9b2b9e7281662b29730fc2880f8e614107d0d14d09be2ede1a6e605a4`.
Source ordering and zero-based row IDs are preserved. No task-specific rows are
removed, deduplicated or filtered by outcomes. Shared policy is `m1-draft-1`;
split is `m1-group-stratified-v1`.

The full learning population is the existing 55,532 training bookings. The
reserved 11,899 validation and 11,899 test rows are not used for fitting,
selection, scoring, stability or PCA fitting. The shared loader reads the raw
CSV to verify identity before selecting training rows.

The inherited manifest used cancellation stratification and duplicate grouping
over all 31 normalized source fields. Therefore training membership is
outcome-informed even though no labels enter the clustering models or their
selection. The same split is retained for consistency with M1. This limits
claims of outcome independence. Since H2 records a later snapshot, the
assumption that these feature values were available at booking entry still
needs team review.

The 11 active source inputs and reasons are:

| Inputs | Intended booking information and limitation |
| --- | --- |
| LeadTime | Planning horizon; log1p reduces right skew |
| ArrivalDateMonth | Planned arrival season; a one-hot category avoids assigning artificial month distances, but does not encode cyclic adjacency |
| Adults, Children, Babies | Party composition; preserve unknown Children and investigate extreme counts |
| Meal, ReservedRoomType | Requested products, subject to possible later amendments |
| MarketSegment, DistributionChannel | Booking channel; correlated fields can overweight channel information |
| IsRepeatedGuest | Prior-guest flag, valid only if based on history before this booking |
| CustomerType | Booking category, subject to timing assumptions |

`IsCanceled`, `ADR`, `ReservationStatus`, `ReservationStatusDate` and all other
non-policy columns are absent. The code rejects target outcomes entering the
model table. Historical cancellation counts, later assigned rooms, booking
changes, waiting duration, high-cardinality identifiers and disputed fields
are not added. PCA is unsupervised and used only for visualization. LDA is
not applicable: introducing cancellation labels through LDA would defeat this
task's unsupervised objective.

## Representation and outlier sensitivity

Each run builds a separate clustering preprocessor through Michael's shared
builder. Training medians fill missing numeric values; LeadTime receives the
configured log1p; numeric fields are standardized. Missing categories use a
marker and categorical inputs receive one-hot encoding with unknown-category
handling. This produces a dense **55,532 by 45** representation.

Both representations use the same training-fitted preprocessing:

- **shared:** unchanged standardized numeric and one-hot columns, preserving
  the M1 representation.
- **bounded3:** an additional clustering-only transformer limits standardized
  numeric outputs to [-3, 3]. One-hot outputs are unchanged. The constant 3 is
  declared before the new search; it is not tuned against test information.

Bounding changes distances and feature influence while keeping every booking
and leaving the source data and shared preprocessor unchanged. It also reduces
the influence of legitimate rare numeric flags, including returning-guest
status. The comparison tests this trade-off; it does not prove that extreme
source values are errors.

| Numeric output | Training values beyond +/-3 | Largest absolute standardized value |
| --- | ---: | ---: |
| LeadTime | 0 | 2.733 |
| Adults | 232 | 4.408 |
| Children | 1,067 | 9.080 |
| Babies | 198 | 120.030 |
| IsRepeatedGuest | 1,328 | 6.389 |

The shared sample includes a booking with 10 recorded babies. Every tested
shared hierarchy isolates at least one booking in a one-row group. Large
silhouette values can then reflect unusual observations rather than useful
segments. The bounded comparison retains that booking and examines a less
extreme distance geometry. See
[outlier diagnostics](../outputs/clustering_m2/final_20261209/outlier_sensitivity.csv).

## Search and comparison protocol

The code writes [protocol.json](../outputs/clustering_m2/final_20261209/protocol.json)
before computing new search scores. The design follows the earlier outlier
investigation, so its results are development evidence rather than independent
confirmation of the chosen settings.

All algorithms are fitted on the **same 5,000 training bookings**, sampled
uniformly without replacement using NumPy seed 42; source IDs are saved in
`comparison_sample.csv`. This fits hierarchy within a practical memory budget.
The shared preprocessor is learned on the full training population and reused
for this conditional comparison. K-Means and GMM also receive full-training
refits, reported separately below. No outcome-stratification is added to the
within-training sample.

Silhouette uses one fixed uniform 3,000-row subset of those 5,000 bookings for
every candidate. Davies-Bouldin uses all 5,000 prepared comparison rows. Both
use original prepared distances, not the 2D PCA plot. An unavailable silhouette
is stored as null with a reason; the sample is not redrawn to improve a score.

| Algorithm | Fixed baseline | Exhaustive search per representation |
| --- | --- | --- |
| K-Means | K=3, k-means++, n_init=10 | K=2 through 8: 7 candidates |
| Agglomerative | Ward, K=3, Euclidean | Ward/complete/average x K=2 through 6: 15 candidates |
| Gaussian mixture | 3 components, diagonal covariance, reg_covar=0.001 | 2 through 6 components x diagonal/tied covariance x reg_covar={0.001,0.01}: 20 candidates |

Total: **84 candidates**, 42 for each representation. Seeds are held fixed
at 42 during search; they are not optimized for a favorable score. K-Means
uses max_iter=300 and tol=0.0001; GMM uses n_init=3, max_iter=300 and the library
tol=0.001 default. All effective parameters and the pinned environment are
recorded in JSON. GMM likelihood, AIC and BIC are diagnostics, not outcome
labels or selection targets. A Gaussian density is an approximation for
one-hot/bounded data, so its likelihood does not establish a correct data
distribution.

An eligible solution must converge, populate every requested cluster, have
every cluster at least **1%** of comparison bookings, have the largest cluster
at most **95%**, and have finite internal scores. These thresholds express
this segmentation objective; they are not universal validity tests and can
exclude real small niches.

Within each algorithm/representation, rank eligible candidates by decreasing
silhouette, then increasing DB, then fewer clusters, then serialized parameters.
The fixed baseline is retained even if ineligible. If no candidate passes the
size rules, the optimized result is marked unavailable. For final comparison, prefer
optimized candidates with mean stability ARI >=0.7, then apply the same
geometry ranking. Selection across representations is conditional on the
declared distance definitions; their metric values are not measurements of
one identical geometry.

## Baseline and optimized results

All numbers in this table use the same 5,000-row comparison population.
Silhouette is sampled as described above; DB uses the complete comparison
population. Stability is described in the following section.

| Representation | Algorithm | Stage | Settings | Silhouette | DB | Mean ARI | Eligible |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| shared | K-Means | baseline | K=3 | 0.575932 | 0.485815 | 0.465418 | No |
| shared | K-Means | optimized | None of 7 candidates eligible | - | - | - | No |
| shared | Hierarchy | baseline | Ward, K=3 | 0.571183 | 0.476975 | 0.449627 | No |
| shared | Hierarchy | optimized | None of 15 candidates eligible | - | - | - | No |
| shared | GMM | baseline | diagonal, 3, reg=0.001 | 0.283002 | 1.992799 | 0.969092 | No |
| shared | GMM | optimized | tied, 2, reg=0.001 | 0.357593 | 2.426093 | 0.656237 | Yes |
| bounded3 | K-Means | baseline | K=3 | 0.148300 | 2.139433 | 1.000000 | Yes |
| bounded3 | K-Means | optimized | K=2 | 0.221048 | 1.854206 | 0.927087 | Yes |
| bounded3 | Hierarchy | baseline | Ward, K=3 | 0.241632 | 1.618698 | 0.910749 | Yes |
| bounded3 | Hierarchy | optimized | Ward, K=3 | 0.241632 | 1.618698 | 0.910749 | Yes |
| bounded3 | GMM | baseline | diagonal, 3, reg=0.001 | 0.122613 | 2.834893 | 0.613085 | Yes |
| bounded3 | GMM | optimized | diagonal, 2, reg=0.01 | 0.211174 | 3.012208 | 1.000000 | Yes |

The bounded hierarchy baseline remains best within its 15-candidate search.
The search found no improvement over its baseline. Bounded GMM improves silhouette but worsens
DB; optimization does not guarantee improvement on every measure. The shared
optimized GMM has a higher silhouette, but its initialization ARI is below
the declared preference and its DB is poorer than the bounded hierarchy.

The bounded optimized GMM sample groups are mainly distinguished by channel
and party composition: 4,031 bookings are all TA/TO channel with no recorded
children or babies and median lead time 103 days; 969 bookings have more
children (mean 0.35), include direct/corporate channels, and have median lead
time 30 days. This suggests that the mixture models booking channels strongly;
the usefulness of these channel-based groups needs practical evaluation.

See [comparison.csv](../outputs/clustering_m2/final_20261209/comparison.csv)
for actual fit times and group shares, and
[results.json](../outputs/clustering_m2/final_20261209/results.json) for every
candidate, warnings, full stability details and source/environment provenance.
Hierarchy timing includes building a full tree and cutting it; the tree is
reused for different K. Stability work, preprocessing and metrics are not
included in model-only fit times. Timing depends on the machine and workload.

## Stability evidence and earlier experiments

For K-Means/GMM baseline and optimized settings, five seeds (42, 7, 21, 84,
123) produce ten pairwise Adjusted Rand Index comparisons on the same 5,000
bookings. ARI matches partitions independently of arbitrary numeric IDs.
High ARI indicates initialization consistency, not business validity or
future-period performance.

Hierarchy is deterministic for a fixed sample/order, so repeating a random
seed alone is not a meaningful check. Instead, three independently sampled
80% subsets are reclustered. ARI compares each with the full reference on its
rows, plus each pair of subsamples on their overlapping bookings: six
comparisons in total. Preprocessing remains fixed on full training; this is
not a full refitted-preprocessing resampling study. Hierarchy and native-model
ARI measure different types of change and should be interpreted separately.

Earlier full-training K-Means exploration is preserved under
`kmeans_search_20261209` and `kmeans_stability_20261209`. Its K=4 mean
initialization ARI was 0.909788, making it a promising candidate before the
outlier-controlled comparison. It was not a final selected cluster count.
Those scores are not pooled with the new sample/representation experiment.
The prior unbounded hierarchy investigation is also preserved under
`agglomerative_20261209`.

## Interpretation of the analysis winner

Bounded Ward K=3 partitions the comparison sample as follows. Names below
are descriptive labels, not confirmed demographic identities.

| ID | Bookings | Share | Main observed characteristics |
| --- | ---: | ---: | --- |
| 0 | 3,692 | 73.84% | About 2.06 adults, very few children; median lead time 102 days; TA/TO channel 91.87% |
| 1 | 1,075 | 21.50% | About 1.01 adults, no recorded children; median lead time 40 days; returning guests 8.09% |
| 2 | 233 | 4.66% | About 1.83 adults and 1.43 children; median lead time 50 days; Online TA market segment 75.11% |

These patterns distinguish larger adult parties booking earlier, primarily
one-adult bookings, and bookings with children. They may help explore channel
and product planning. H2 has no customer identifier, so the groups describe
bookings rather than unique customers. Their value for hotel operations still
needs testing on later bookings. This analysis does not measure spending or
cancellation risk.

Means/medians are computed in source units, ignoring missing values; missing
counts and full category proportions are saved alongside each profile.
Read the [Ward profiles](../outputs/clustering_m2/final_20261209/bounded3_agglomerative_optimized_profiles.csv)
and corresponding category table rather than interpreting one-hot distances
as customer traits.

## Full-training assignment pipeline

After the sample comparison, bounded optimized K-Means and GMM are separately
fitted on all 55,532 training bookings. These fits retain the training-fitted
representation; no validation/test refit occurs. Their scores are reported
separately from the hierarchy sample metrics.

| Full-training model | Silhouette on fixed 3,000 training rows | DB on all training rows |
| --- | ---: | ---: |
| K-Means, K=2 | 0.218128 | 2.095301 |
| GMM, diagonal, 2, reg=0.01 | 0.201415 | 2.910919 |

The final K-Means assignment groups contain **40,285** and **15,247** bookings.
Group 0 averages 2.06 adults, median lead time 111 days, and 0.62% returning
guests. Group 1 averages 1.22 adults, median lead time 18 days, and 7.08%
returning guests. These are a broader two-group assignment than the three-group
hierarchical analysis. Full-training refits are not subjected to an additional
seed search; the stability numbers elsewhere refer to the comparison sample.

The saved pipeline includes a feature-schema guard, fitted shared preprocessor,
bounded numeric transformer and fitted K-Means. It is stored under ignored
`artifacts/clustering_m2/final_20261209/`, with metadata/checksum, the exact
training assignments, and a fitted visualization PCA. Reload consistency is
checked during training and independently across all training assignments.
New bookings are assigned directly by the saved K-Means model.

## Figures and dimensionality reduction

![Final assignment and group sizes](../outputs/clustering_m2/final_20261209/final_clusters.png)

![All three bounded baseline/optimized models](../outputs/clustering_m2/final_20261209/bounded3_comparison_pca.png)

![Bounded Ward hierarchy](../outputs/clustering_m2/final_20261209/bounded3_agglomerative_optimized_dendrogram.png)

PCA is a two-component display, not an input to clustering or metric selection.
The final display PCA is fitted on all training rows and plots a reproducible
10,000-row subset; explained variance is recorded in `results.json:pca` and
axis labels. Comparison panels use one PCA fitted to the comparison sample
per representation and identical coordinates for all algorithms/stages.
Two components allow a readable plot but discard part of the information.
Dendrograms show the last 30 branches of each selected hierarchy, using the
same 5,000-booking comparison sample.

## Application and verification

The shared CLI retains every old command and adds `cluster run`, `cluster view`
and `cluster predict`. Viewing loads JSON/CSV evidence without retraining.
Prediction validates exactly the saved 11 fields, reuses Zeina's field-level
semantics, checks the artifact checksum and loads the saved pipeline. It does
not learn from the new booking. Unknown categorical levels and missing Children
are handled by fitted preprocessing; arbitrary extra IDs/outcomes are rejected.

The independent verifier checks all 84 trials and selected parameters, exact
sample membership, profile totals, source identity/checksums, artifact reload,
all training assignments and recomputed final metrics. Tests cover numeric
bounds, schema/target rejection, field semantics, ranking, tiny-cluster
rejection, preserving existing output, no-retraining inference, tampering and
CLI compatibility. See `verification.json` and `validation_summary.json` for
the executed checks.

The pre-submission full test suite passed **253 tests and 2 subtests** on
9 December 2026. Seven added M2 integration tests check training-only requests,
outcome rejection, training row IDs and custom-configuration propagation.
Two additional tests check that source verification accepts Git line-ending
conversion while rejecting changed code. The three
example bookings were assigned through the saved K-Means pipeline without
retraining; `pip check` found no broken requirements. Source data, M1 results
and teammate outputs were checked for changes and remained identical.

## Contributions and team integration

Aya's additions are clustering experiments, sensitivity/stability, metrics,
profiles, figures, saved models, tests and this report. The implementation
uses Michael's shared preprocessor and split, and Zeina's data/input rules.
The clustering commands were added to `main.py`, and its compatibility test
was updated. Regression and classification code and outputs are unchanged.

Makarious can use these commands in the team application. The review ZIP
contains the code, report and results; raw data, environments and fitted
models are excluded. The team must complete review and record the submitted
commit SHA before final submission.

## Reproduce and demonstrate

See [the exact setup, run, view, prediction and verification commands](../docs/clustering_m2_guide.md).
The pinned shared requirements are unchanged. Start by running:

```powershell
.\venv\aya-m2\Scripts\python.exe -B main.py cluster view
.\venv\aya-m2\Scripts\python.exe -B main.py cluster predict --input examples/clustering_m2_bookings.csv --output outputs/tmp/clustering_assignments.csv
```

Regeneration requires new output/artifact directories so earlier evidence is
not overwritten. Keep local fitted artifacts available for the discussion;
recreate them with the documented command on another machine. Source repository:
https://github.com/City-Hotel-Booking/City-Hotel-Booking-ML
