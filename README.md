# AFCS 2025 Forecasting Pipeline

A streamlined pipeline to go from raw sales data to a final ensemble submission.

## 0. Data Requirements
Place the following files in the `raw_data/` directory:
- `calendar_afcs2025.csv`
- `sell_prices_afcs2025.csv`
- `sales_train_validation_afcs2025.csv`
- `sales_test_validation_afcs2025.csv`
- `sales_test_evaluation_afcs_2025.csv`
- `sample_submission_afcs2025.csv`

## 1. Installation
Install the required Python packages:
```bash
pip install -r requirements.txt
```

## 2. Data Preprocessing
Converts raw CSVs into processed Parquet/CSV files with feature engineering (lags, rolling windows, Fourier terms).
```bash
python3 all_models/preprocess.py
```
*Output: `all_models/data/`*

## 2. Model Training & Forecasting
Run each model to generate 12-month Cross-Validation (CV) results and Test forecasts.
```bash
python3 all_models/run_snaive_7.py
python3 all_models/run_snaive_365.py
python3 all_models/run_ridge.py
python3 all_models/run_lightgbm.py
python3 all_models/run_prophet.py
```
*Output: `all_models/outputs/{model_name}/` (includes `cv_results.csv`, `test_forecasts.csv`, and `diagnostics.png`)*

## 3. Ensemble & Submission
Selects the best model combination based on CV performance and generates the final submission file.
```bash
python3 all_models/test_ensembles.py
```
*Output: `all_models/outputs/submission.csv`*

---
**Note:** All scripts depend on `all_models/utils.py` for data loading and metric calculation.
