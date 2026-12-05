# Paula's Milestone 2 ADR regression handoff

## Outcome

The selected model is **forest_tuned**. On 11,899 reserved bookings, it achieved MAE **11.5966**, RMSE **19.1787**, and R² **0.7952**. The mean absolute error is in the same units as recorded ADR. No test rows entered the search, model choice, preprocessing fit or final fit. The exact training-only refit used for validation was frozen before this test. The task owner confirmed team approval for this final test and explicitly approved using this PC's environment on 5 December 2026.

## Development comparison

All 55,532 eligible training rows used Michael's same five group-preserving folds. Every searched candidate fitted preprocessing inside each fold. Each family had one fixed configuration and an exhaustive two-configuration search. A separate fixed linear model used 95%-variance PCA. The searches selected parameters by lowest mean training-fold MAE. The seven refitted candidates were then compared once by lowest frozen validation MAE on 11,899 bookings. Ties used declaration order.

| Candidate | Selected search setting | CV MAE | Validation MAE | Validation RMSE | Validation R² | Training refit seconds |
|---|---|---:|---:|---:|---:|---:|
| linear_baseline | fixed | 17.5476 | 18.1992 | 54.9850 | 0.2689 | 1.0602 |
| linear_tuned | fit_intercept=False | 17.5472 | 18.2012 | 54.9862 | 0.2689 | 1.0930 |
| forest_baseline | fixed | 11.3606 | 12.3869 | 52.6563 | 0.3295 | 5.0973 |
| forest_tuned | min_samples_leaf=2 | 10.9976 | 12.0596 | 52.5652 | 0.3318 | 4.6672 |
| boost_baseline | fixed | 13.5932 | 15.0025 | 53.7516 | 0.3013 | 2.4439 |
| boost_tuned | max_leaf_nodes=63 | 12.7631 | 14.2773 | 53.4685 | 0.3087 | 2.7092 |
| linear_pca | fixed | 20.9441 | 23.4596 | 58.0918 | 0.1839 | 0.7527 |

Full estimator settings, search spaces, fold scores, seed, runtime, dimensionality and trial timing are in each candidate's CV JSON. The forest fixed 40 trees, 70% feature sampling and five observations per leaf, then searched two and ten observations per leaf. Boosting used absolute-error loss, disabled internal early stopping and searched 15 versus 63 leaves. Ordinary least squares compared including and omitting the intercept. Under full categorical encoding these linear parameterizations can yield nearly identical predictions. The M1 linear and existing fixed tree experiments remain available separately.

The linear model's validation MAE moved from 18.1992 to 23.4596 under PCA. Both used the same linear model and preprocessing. PCA retained the smallest component count meeting the declared 95% threshold, which preserves most input variance without using ADR. Fitted PCA summary: `{"representation": "pca", "prepared_features": 50, "components": 21, "explained_variance_ratio": [0.1450079239049689, 0.13141773890306263, 0.09531323506547036, 0.0828257402571349, 0.07775152106806041, 0.07596407844922246, 0.06900436421511376, 0.053445347050003825, 0.043488083256417835, 0.03629929505518581, 0.023905060940755087, 0.022416102300829892, 0.018902118577073395, 0.01731796799525124, 0.013761028552228239, 0.009747103324353945, 0.008059142859638645, 0.007980950187945734, 0.007866088130287718, 0.007389250859066767, 0.007182106652655454], "cumulative_explained_variance": 0.9550442476047268}`.

The validation booking at source row 8455 recorded ADR 5,400.00. The selected model predicted 79.09. Squaring that residual gives it disproportionate influence on RMSE. The linear baseline produced 58 negative validation predictions because unconstrained least squares can extrapolate below zero. The selected model produced 0 on validation and 0 on test. No prediction clipping or score-driven row deletion was applied. All finite ADRs remain eligible, including canceled, zero-rate and extreme bookings.

## Integration and reproduction

Use the shared base commit `c898a576f3c927c65a116241b9266d512fe1a780` (Michael's PR #13, based on merged main `12402d9`). The branch contains Paula's implementation and evidence. The project ZIP is a regression-only overlay for that revision. Keep H2.csv at `data/H2.csv`. Install the repository's `requirements-dev.txt`. Source and outer split identity are checked by the shared loader. The run's fold fingerprint was `369f17b95f14d79a131b8924f54bad26a67e1ba565179fe5e6271839344f71a4`. Every fitted-model JSON uses the shared result schema.

The requested reference environment is Python 3.13.6, NumPy 2.5.4 and SciPy 1.18.1. This approved run used Python 3.11.9, NumPy 2.4.6 and SciPy 1.17.1. The other direct pins matched, including scikit-learn 1.9.1. Test evidence: 224 passed and two subtests passed. Exact numerical and timing reproduction under the reference environment has not been verified. Source modules were assembled from the shared revision in a working directory without a Git HEAD, so the raw run records leave that field null.

From the project root:

```powershell
python -m pytest -q -p no:cacheprovider
python -m src.regression.milestone2 develop --output outputs/regression_m2_reproduction
```

The development command requires a fresh destination. To reproduce the already authorized final evaluation for the same frozen model, the corresponding command is `python -m src.regression.milestone2 final --output outputs/regression_m2_reproduction`. Existing final evidence is protected from overwriting. Do not use test results to select a different model.

For the application, put the separately supplied `regression.joblib` beside `freeze.json` in `outputs/regression_m2/`. Keep the binary outside Git and the course submission ZIP. The frozen metadata contains the SHA-256 digest, ordered input fields and three validated example bookings with predictions. Load the trusted model once on startup:

```python
import json
from pathlib import Path
from src.regression.milestone2 import load_regression, predict_booking
from src.settings import load_config

directory = Path("outputs/regression_m2")
config = load_config(Path("config.yaml"))
model = load_regression(directory)
example = json.loads((directory / "freeze.json").read_text())["examples"][0]
adr = predict_booking(model, example["booking"], config)
assert abs(adr - example["predicted_adr"]) < 1e-9
```

The booking validator handles input names, types, categories and missing Children. Development verified exact reload predictions on every validation row. H2 is a later booking snapshot. These results describe recorded ADR under provisional booking-entry assumptions and a group-random split. They do not establish a future-period forecasting error or a causal pricing recommendation. Michael's individual review of the chosen search spaces is still unconfirmed.
