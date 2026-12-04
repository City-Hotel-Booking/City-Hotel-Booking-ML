# Member 2 M2 handoff

Owner: Michael. Based on main `12402d9`, including Zeina's merged data review
and booking validator. The shared split and feature-policy versions are
unchanged. Historical checkouts and existing virtual environments are preserved.

## Implemented deliverables

| Deliverable | Files / evidence |
| --- | --- |
| Common development contract | `development_protocol_m2.md`; `config.yaml:evaluation` |
| Aligned duplicate IDs and training folds | `src/tuning/folds.py`; `tests/test_tuning_folds.py` |
| Reusable original/PCA/LDA pipelines | `src/preprocessing/representations.py`; `tests/test_representations.py` |
| Shared bounded grid/random search and run records | `src/tuning/search.py`; `tests/test_tuning_search.py` |
| Real-training transformation diagnostics | `src/tuning/checks.py`; `tests/test_development_checks.py` |
| Exclusive M2 evidence writes | Backward-compatible `save_result(..., overwrite=False)`; result tests |
| Workflow leakage audit | `leakage_audit_m2.md` |
| Owner usage and reproduction | `../docs/member2_m2.md` |

The utilities support model owners; they do not replace their experiments.
No model-family winner, scientific approval, threshold selection, final test
score or final application completion is claimed by this contribution.

## Immediate owner actions

- Paula/Youssef: adopt the checked training folds and declare family-specific
  baseline/search spaces. Use fresh full pipelines and the same task folds.
  Report all families and required representations, not just the winner.
- Zeina and relevant owners: resolve or explicitly retain the scientific
  limitations in `decisions.md`; do not silently alter populations/features.
- Aya: keep the M1 reference; coordinate/document any outcome-independent
  development population before clustering optimization. Do not use targets
  for parameter selection or reserved test rows for development fitting.
- Makarious: use the shared interfaces/result fields and Zeina validator,
  assemble real owner comparison records, then load selected complete artifacts
  without training on application startup.
- Michael: review actual owner searches/representation comparisons and append
  the final selection/test/inference evidence to the living M2 leakage audit.

## Execution record

The pre-change suite on merged main passed 153 tests and two subtests in the
preserved Python 3.11.9 environment. That environment is not the shared target.
The unchanged pinned requirements require a compatible Python version.

A separate Python 3.13.6 environment is installed under ignored
`venv/m2-py3136`. Every direct pin in `requirements.txt` and
`requirements-dev.txt` matches exactly; `python -m pip check` reports no broken
requirements. No dependency file or existing environment was changed.

Executed in that shared environment on 4 December 2026:

- `python -B -m pytest -q -p no:cacheprovider`: **220 passed, 2 subtests passed**
  in 26.07 seconds, without warnings. These include 67 additional tests beyond
  the merged Zeina main baseline.
- Independent source/output reconciliation through the existing
  `scripts.verify_outputs.verify` API: passed. Its write-producing CLI was
  not used, preserving M1 `outputs/verification.json`.
- `git diff --check`: passed; new guide relative links resolve.

The training-fold representation check is recorded separately after the
implementation commit so its evidence can identify an immutable code revision.
