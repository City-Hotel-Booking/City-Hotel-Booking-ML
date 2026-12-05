# Using Member 2's M2 evaluation support

The shared protocol is [here](../reports/development_protocol_m2.md). Start
from latest merged main, use Python 3.13.6 and the two unchanged pinned
requirements files. Keep H2 local. Commands below run from the repository root.
The utilities are implemented; the model searches shown are examples for their
owners, not claims of completed task experiments.

## Public interfaces

| Interface | Contract |
| --- | --- |
| `get_duplicate_groups(root, config=...)` | M1-rule hashes indexed by source row_id; validates checksum and outer containment |
| `load_training_data(task, root, config=...)` | TrainingData with policy X, target y, aligned groups and provenance |
| `make_group_folds(task, X, y, groups, config=...)` | Checked positional train/held-out arrays |
| `fold_fingerprint(X, folds)` | Digest of source-row held-out assignments |
| `build_model_pipeline(...)` | Fresh schema/preprocessing/original-PCA-LDA/model pipeline |
| `run_search(...)` | SearchOutcome containing fitted training pipeline and serializable evidence |

Implementations live in `src/tuning/{protocol,folds,search,checks}.py` and
`src/preprocessing/representations.py`. Existing M1 builders/interfaces remain
usable. `config.yaml:evaluation` defines defaults; unknown settings fail.

## Regression owner example

```python
from pathlib import Path
from sklearn.linear_model import LinearRegression
from src.settings import load_config
from src.tuning.folds import load_training_data
from src.tuning.search import run_search

root = Path.cwd()
config = load_config(root / "config.yaml")
data = load_training_data("regression", root, config=config)

baseline = run_search(
    data, LinearRegression(), {}, config=config, project_root=root,
    stage="baseline", output_path="outputs/regression/m2_linear_baseline_cv.json",
)
tuned = run_search(
    data, LinearRegression(), {"model__fit_intercept": [True, False]},
    config=config, project_root=root, representation="original",
    output_path="outputs/regression/m2_linear_tuned_cv.json",
)
print(tuned.record["metrics"]["cv_mae"])
pipeline = tuned.pipeline
```

This small valid search illustrates the interface, not a recommendation that
two intercept settings form the complete regression study. Paula defines the
justified spaces and budgets for all selected families. For HGB use
`HistGradientBoostingRegressor(early_stopping=False)` and `require_dense=True`;
tree-family original experiments may use `model_family='tree'`.

To compare PCA, repeat a declared configuration/search with
`representation='pca', pca_components=0.95`, a new output path and identical
task folds/population/preceding preprocessing. A component search uses
`reduce__n_components`. PCA variance fractions require the full solver used
by the factory. Invalid/infeasible settings fail instead of changing the data.

## Classification owner example

```python
from sklearn.linear_model import LogisticRegression

data = load_training_data("classification", root, config=config)
outcome = run_search(
    data, LogisticRegression(max_iter=2000), {"model__C": [0.1, 1.0, 10.0]},
    config=config, project_root=root, representation="lda",
    output_path="outputs/classification/m2_logistic_lda_cv.json",
)
```

Repeat the declared comparison with `original`, `pca` and `lda`. LDA has one
component for the binary target. The search refit uses training only; request
the frozen validation subset separately for the owner's declared comparison.
Do not pass validation/test into `TrainingData` or retune from their scores.

Random search uses `search_type='random', n_iter=20` and the same protocol seed.
Finite candidate lists and standard frozen SciPy distributions are recorded.
It samples once and evaluates the explicit sampled list through GridSearchCV;
this allows preflight validation of every candidate and reproducible evidence.
Use distributions only for parameters the owner has justified. Seeds/worker
counts and shared processing-step replacement are not search dimensions.

## Booking input and artifact handoff

```python
from src.data.booking_input import validate_booking_input

row = validate_booking_input(task, booking, config=config)
prediction = pipeline.predict(row)
```

The schema guard also rejects extra outcomes/IDs or missing feature columns
when the pipeline is called directly. Zeina's validator owns field-level
semantics; see [booking input](booking_input.md). Unknown categories and missing
Children are handled by the fitted preprocessor, without refitting.

After the owner freezes selection and runs the agreed final evaluation, save
the **entire** pipeline using joblib under ignored `artifacts/`. Save task,
feature order, source/policy/split/protocol versions, revision, representation,
environment, class/probability ordering and chosen threshold alongside it.
Verify predict/probability consistency after reload. `SearchOutcome.pipeline`
alone is a training-fitted development candidate, not a final selection claim.
Model artifacts stay local for the demo and outside the submission ZIP.

## Verification commands

Use the interpreter from the compatible environment, for example:

```powershell
.\venv\m2-py3136\Scripts\python.exe -B -m pip check
.\venv\m2-py3136\Scripts\python.exe -B -m pytest -q -p no:cacheprovider
.\venv\m2-py3136\Scripts\python.exe -B -m src.tuning.checks
```

The last command verifies original/PCA transformations for all five regression
folds and original/PCA/LDA for all five classification folds. It removes the
estimator steps before fitting, so it produces no model-performance scores.
It checks held-out transformations and compatibility with Zeina's booking
payload, records environment/source hashes and writes:

- `outputs/evaluation_m2/fold_manifest.csv`: source ID and each task's fold.
- `outputs/evaluation_m2/verification.json`: counts, digests, fold diagnostics,
  PCA variance, environment and provenance.

Use `--output-dir outputs/tmp/member2-recheck` for a separate rerun. Existing
nonempty evidence directories are rejected. Environment mismatch is reported
separately from transformation integrity and causes CLI exit code 2. This
command never scores the frozen validation or supervised test set.
