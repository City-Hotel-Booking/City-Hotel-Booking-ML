# City Hotel Dashboard

Streamlit dashboard for the City Hotel H2 project: saved EDA, regression
(recorded ADR), classification (cancellation = 1), clustering, and booking
predictions from saved models. It never trains or edits results.

## Run (from the project root)

```bash
python -m pip install -r requirements.txt
streamlit run app/dashboard.py
```

Run the commands above from the repository root.
Data and model paths are resolved relative to the project location.

## Required local artifacts

- `outputs/data/split_metadata.json`, `outputs/eda/{figures,tables}/`
- `outputs/regression_m2/` and `outputs/classification_m2_youssef_20261206/`:
  `comparison.csv`, `*_cv.json`, `*_validation.json`, `freeze.json`,
  `final_test.json`
- `outputs/clustering_m2/final_20261209/`: comparison, selection, results,
  profile CSVs and saved figures
- Booking Prediction only: `regression.joblib`, `classification.joblib`,
  their `freeze.json` and validation records, and `config.yaml`

Saved-result pages work without the model binaries. Integrity failures are
reported and never bypassed.
