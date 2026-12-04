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

The real-H2 training-fold check passed on the clean implementation snapshot
`103634fbe9a00a17a6c37a14d4d3cef7798cda5d` in 52.00 seconds. Its receipts are
[verification.json](../outputs/evaluation_m2/verification.json) and
[fold_manifest.csv](../outputs/evaluation_m2/fold_manifest.csv).

| Verification | Observed result |
| --- | --- |
| Eligible rows and exact groups | 55,532 rows / 30,050 groups in each supervised task |
| Outer and inner group containment | No crossings; every eligible row held out once |
| Training-only representations | 25 successful fold/representation fits: regression original/PCA and classification original/PCA/LDA across five folds each |
| PCA default | 21 components in every fold, retaining at least 95% variance |
| Binary LDA | One component in every classification fold |
| Zeina booking payload | Transforms successfully using every fitted fold representation |
| Environment | Python 3.13.6 and every shared direct pin matched |
| Source/outer assignment protection | H2, split manifest and split metadata hashes unchanged |
| Model/final-test evaluation | No model estimator fitted; neither validation nor final test scored |

The regression held-out fold sizes are 10,789 / 10,918 / 11,886 / 10,955 /
10,984. Classification sizes are 11,106 / 11,106 / 11,107 / 11,106 / 11,107.
Unequal group sizes explain the regression imbalance; primary search scores
average fold scores as specified in the protocol. These checks do not satisfy
the owners' required model-performance comparisons.

The fold fingerprints are:

```text
regression:     369f17b95f14d79a131b8924f54bad26a67e1ba565179fe5e6271839344f71a4
classification: dff3312f931837e6ed12f0ddb48b898e1cbe0d7552151e5be7aed5c7c7e0df33
```

The implementation snapshot is recorded separately from the later evidence
commit. Existing M1 experiment outputs, milestone/task reports and M1 audit,
shared requirements, feature policy and split/preprocessing builders have no
diff from the merged base. Regenerating both tasks' folds also reproduced the
recorded fingerprints and every assignment in the committed CSV.
