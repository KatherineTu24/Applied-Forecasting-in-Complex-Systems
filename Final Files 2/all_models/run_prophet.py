import pandas as pd
import numpy as np
from prophet import Prophet
from joblib import Parallel, delayed
from utils import load_data, save_results, run_cv, save_interpretation, run_diagnostics
import logging
import warnings
import os
import sys
import shutil
from contextlib import contextmanager, redirect_stderr, redirect_stdout

# Configuration
N_JOBS = 4

tmp_dir = os.path.abspath("all_models/tmp")
os.makedirs(tmp_dir, exist_ok=True)
os.environ["TMPDIR"] = tmp_dir

logging.getLogger('prophet').setLevel(logging.CRITICAL)
logging.getLogger('cmdstanpy').setLevel(logging.CRITICAL)
warnings.filterwarnings("ignore")

@contextmanager
def suppress_stdout_stderr():
    with open(os.devnull, 'w') as fnull:
        with redirect_stderr(fnull) as err, redirect_stdout(fnull) as out:
            yield (err, out)

def fit_predict_item(item_id, train_item, test_item, return_coefs=False, return_fitted=False):
    try:
        train_item['date'] = pd.to_datetime(train_item['date'])
        test_item['date'] = pd.to_datetime(test_item['date'])
        
        regressors = ['snap_TX', 'is_weekend']
        regressors = [c for c in regressors if c in train_item.columns]
        
        df_train = train_item[['date', 'sales'] + regressors].rename(columns={'date': 'ds', 'sales': 'y'})
        
        model = Prophet(
            n_changepoints=3,
            changepoint_prior_scale=0.025,
            yearly_seasonality=False,
            weekly_seasonality=True,
            daily_seasonality=False
        )
        
        for col in regressors:
            model.add_regressor(col)
            
        with suppress_stdout_stderr():
            model.fit(df_train)
        
        df_test = test_item[['date'] + regressors].rename(columns={'date': 'ds'})
        forecast = model.predict(df_test)
        
        preds = forecast['yhat'].values.clip(min=0)
        res = [item_id, preds]
        
        if return_coefs:
            from prophet.utilities import regressor_coefficients
            coefs = regressor_coefficients(model)
            coef_dict = {row['regressor']: row['coef'] for _, row in coefs.iterrows()}
            res.append(coef_dict)
        if return_fitted:
            fitted = model.predict(df_train)['yhat'].values.clip(min=0)
            res.append(fitted)
            
        return tuple(res)
    except Exception:
        res = [item_id, np.zeros(len(test_item))]
        if return_coefs:
            res.append({})
        if return_fitted:
            res.append(np.zeros(len(train_item)))
        return tuple(res)

def prophet_predict(train_df, test_df, return_coefs=False, return_fitted=False):
    train_df = train_df.sort_values(['id', 'date'])
    test_df = test_df.sort_values(['id', 'date'])
    items = train_df['id'].unique()
    
    train_groups = {i: df for i, df in train_df.groupby('id')}
    test_groups = {i: df for i, df in test_df.groupby('id')}
    
    results = Parallel(n_jobs=N_JOBS)(
        delayed(fit_predict_item)(i, train_groups[i], test_groups[i], return_coefs, return_fitted) 
        for i in items if i in test_groups
    )
    
    res_dict = {r[0]: r[1] for r in results}
    test_items = test_df['id'].unique()
    preds = np.concatenate([res_dict[i] for i in test_items])
    
    final_res = [preds]
    if return_coefs:
        coef_list = [r[2] for r in results if r[2]]
        final_res.append(coef_list)
    if return_fitted:
        fitted_dict = {r[0]: r[3 if return_coefs else 2] for r in results}
        train_items = train_df['id'].unique()
        fitted = np.concatenate([fitted_dict[i] for i in train_items])
        final_res.append(fitted)
        
    return tuple(final_res) if len(final_res) > 1 else final_res[0]

def main():
    try:
        train, val, test = load_data()
        print("Running standard Prophet forecast, extracting coefficients and fitted values...")
        val_preds, coef_list, fitted_train = prophet_predict(train, val, return_coefs=True, return_fitted=True)
        test_preds = prophet_predict(pd.concat([train, val]), test)
        
        # Diagnostics
        print("Running diagnostics for Prophet...")
        train_sorted = train.sort_values(['id', 'date'])
        agg_actual = train_sorted.groupby('date')['sales'].sum()
        agg_fitted = train_sorted.assign(fitted=fitted_train).groupby('date')['fitted'].sum()
        run_diagnostics('prophet', agg_actual, agg_fitted, agg_actual.index)
        
        # Aggregate coefficients
        if coef_list:
            coef_df = pd.DataFrame(coef_list)
            interpretation = coef_df.describe().T.reset_index().rename(columns={'index': 'regressor'})
            save_interpretation('prophet', interpretation)
        
        val['sales_hat'] = val_preds
        test['sales_hat'] = test_preds
        save_results('prophet', val, test, train)
        
        print("\nStarting 12-month Cross-Validation for Prophet...")
        run_cv('prophet', prophet_predict, n_months=12)
    finally:
        if os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir)
            print(f"Cleaned up {tmp_dir}")

if __name__ == "__main__":
    main()
