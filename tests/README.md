# Focused checks

Owners add focused tests with their implementations. Member 2's policy, split, and preprocessing checks are in test_policy.py, test_split.py, and test_builders.py. Model-owner tests are in the corresponding task test modules.

- Member 1: loader/source-label checks, padded strings, and meaningful not-applicable values.
- Member 2: disjoint reproducible splits, stable row IDs, approved input lists, unseen categories, and training-only learned preprocessing.
- Members 3 and 4: shared split use, required validation metrics, and no test evaluation in M1 runners.
- Member 5: outcome columns excluded from fitting and parameter selection; recorded sampling if used.
- Member 6: command routing and common result-record format.

Run python -m pytest tests from the project root with development dependencies installed. Passing split tests does not establish that the model experiments are complete.

M2 adds `test_tuning_folds.py`, `test_representations.py`,
`test_tuning_search.py` and `test_development_checks.py`. These test source/group
alignment, train-only CV, fit boundaries, transform reuse, reproducibility,
memory guards, hidden-holdout rejection, evidence preservation and pipeline
reloads. Synthetic fixtures are software checks, not hotel performance results.
Real-training transformation evidence is generated separately by
`python -m src.tuning.checks`; no final supervised test scoring is performed.

