# Team Contributions and Workflow

> Responsibilities, shared experiment rules and review for City Hotel Booking.

## Contributions

| Member | GitHub | Responsibility |
| --- | --- | --- |
| Zeina | [zeihany0375](https://github.com/zeihany0375) | Data loading, validation, EDA, M2 data review, frozen split, task-data preparation and booking-input validation |
| Michael | [MichaelHany48](https://github.com/MichaelHany48) | Feature policy, preprocessing, group-aware CV/search, PCA/LDA support and leakage audit |
| Paula | [PaulaAdelDev](https://github.com/PaulaAdelDev) | Regression baselines, tuning, PCA comparison, final evaluation and saved-model inference |
| Youssef | [youssefklopp-del](https://github.com/youssefklopp-del) | Classification baselines, tuning, PCA/LDA, threshold selection, final evaluation and saved-model inference |
| Aya | [ayaoraby63](https://github.com/ayaoraby63) | Clustering searches, stability, profiles, visualization and saved assignment pipeline |
| Makarious | [makarioussafa](https://github.com/makarioussafa) | Shared command/result integration, Streamlit dashboard, inference integration, documentation and verification |

## Shared Environment and Experiment Rules

- Start from reviewed `main`; use Python **3.13.6** and the pinned
  `requirements.txt` / `requirements-dev.txt` environment.
- Preserve source bytes, row IDs, `m1-group-stratified-v1` and `m1-draft-1`.
  Record any proposed policy change before running experiments.
- Fit learned preprocessing and reduction inside training folds; use shared
  group-aware supervised CV/search interfaces.
- Keep CV, validation and final test evidence separate. Final supervised
  test evaluation is recorded; do not repeat it for tuning or selection.
- Use documented unsupervised criteria for clustering, recording the
  population, representation, metric sampling and stability method.
- Reuse frozen pipelines and the saved classification threshold for inference,
  without training on application startup.
- Keep unsupported assumptions explicit; never fabricate missing metrics
  or overwrite previous experiment evidence.

See the [development protocol](reports/development_protocol_m2.md),
[decision tracker](reports/decisions.md) and
[M2 leakage audit](reports/leakage_audit_m2.md).

## Results and Local Models

| Task | M2 evidence | Local model |
| --- | --- | --- |
| Regression | `outputs/regression_m2/` | `regression.joblib` beside its freeze/validation records |
| Classification | `outputs/classification_m2_youssef_20261206/` | `classification.joblib` beside its freeze/validation records |
| Clustering | `outputs/clustering_m2/final_20261209/` | Bundle under `artifacts/clustering_m2/final_20261209/` |

Preserve M1 evidence. Use the common result writer with `overwrite=False`
for new records, retaining settings, versions, population, metrics, timings
and commands. Document departures and limitations in the task report.

## Review Workflow

1. Create a focused branch from current merged `main`.
2. Preserve owner implementations and explain necessary corrections.
3. Run relevant checks and inspect the diff, including new files.
4. Stage specific files, push the branch and open a pull request.
5. Resolve feedback and obtain another member's review.
6. Use **Create a merge commit** to preserve contribution history.

Michael reviews Makarious's changes; Makarious reviews Michael's.
Either may review model-owner work. Authors do not approve their own PRs.

## Verification and Packaging

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -B -m pytest tests -q -p no:cacheprovider
git diff --check
```

For dashboard changes, check all pages/selectors, stored prediction examples,
invalid inputs and unavailable-model handling. Software checks do not replace
scientific experiments. Launch instructions are in [README](README.md).

Commit code, configuration, requirements, tests, documentation and relevant
result tables/figures. Exclude raw H2, fitted binaries, environments, caches,
scratch files, secrets and local submission packages; retain `artifacts/README.md`.

The final ZIP must identify the repository and submitted commit, include
the applicable report, and exclude fitted artifacts. Keep original model
bundles locally for the discussion and live predictions.
