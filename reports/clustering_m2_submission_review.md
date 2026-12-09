# M2 clustering submission review

Checked on 9 December 2026 against the lessons from the M1 review.
The M1 instruction to remove M2 algorithms applies to the old M1 PR only.
M2 requires the three algorithms, tuning, visualizations and application routes.

| Review point | M2 finding |
| --- | --- |
| Latest shared code | Remote main verified as `d590d37b03ad02cd01466fee6f2731b396e8fbc5`; current branch contains it |
| Contribution scope | Clustering changes plus focused shared CLI, README and compatibility-test changes |
| Other members' work | 16 pre-existing regression output changes are outside the clustering package and must not be staged with this contribution |
| Source and split | H2 and frozen assignments preserved; all fitting uses the existing training subset |
| Baseline and optimized comparisons | All three algorithms covered in the bounded representation; failed eligibility in original-representation searches is reported |
| Preprocessing | M1 shared representation retained; bounded3 is documented separately with its trade-offs |
| Reproduction | Exact parameters, commands, features, checksums, environment, sampling and distinct timings are recorded |
| Tests | Full current repository: 253 tests and 2 subtests passed; seven M2 contract checks and two source-checksum portability checks added |
| Consistency | Independent verifier reconciles 84 trials, sample membership, selected parameters, profiles and saved assignments |
| Reporting | Sample/full-training populations are separated; stability on the comparison sample is not claimed as a full-training stability study |
| Packaging | Review ZIP excludes raw data, fitted artifacts, environments, temporary files and unrelated working changes |
| Review status | M2 contribution prepared for code review; scientific approval remains pending |

The temporary ZIP extraction used during testing was moved outside the Git
checkout after it caused duplicate pytest collection. Only the repository's
actual test suite is now discovered. The new preprocessing-fit test also uses
a temporary synthetic CSV, avoiding dependence on the full H2 file.

## Before sending

Run `scripts/check_clustering_submission.py` to generate the exact clustering
file list. Do not stage the entire working folder: it includes unrelated
regression changes. The check reads the diff against `origin/main`, including
untracked clustering files, and refuses unrelated staged changes.

```powershell
.\venv\aya-m2\Scripts\python.exe -B scripts/check_clustering_submission.py --write submission/clustering_m2_preflight.json
```

The sibling `submission/clustering_m2_preflight.paths.txt` is a path list for
selective staging. Review it before using it.

The shared booking-entry assumptions and the inherited outcome-stratified
training membership still need scientific team review. The report states
these limitations; the audit does not grant approval or claim a fully
outcome-independent population. Makarious remains responsible for combined
application/report assembly and the actual final submission commit SHA.
