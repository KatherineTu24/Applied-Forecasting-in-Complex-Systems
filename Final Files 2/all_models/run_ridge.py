import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from joblib import Parallel, delayed
from utils import load_data, save_results, run_cv, save_interpretation, run_diagnostics

def fit_predict_item(item_id, train_item, test_item, exog, return_coefs=False, return_fitted=False):
    try:
        train_clean = train_item.dropna(subset=exog + ['sales'])
            
        X_train, y_train = train_clean[exog].values, train_clean['sales'].values
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        model.fit(X_train, y_train)
        
        preds = model.predict(test_item[exog].fillna(0).values).clip(min=0)
        res = [item_id, preds]
        
        if return_coefs:
            res.append(model.named_steps['ridge'].coef_)
        if return_fitted:
            # Return fitted values aligned with original train_item
            fitted = np.full(len(train_item), np.nan)
            mask = train_item[exog].notna().all(axis=1)
            if mask.any():
                fitted[mask] = model.predict(train_item.loc[mask, exog].values).clip(min=0)
            res.append(fitted)
            
        return tuple(res)
    except Exception as e:
        res = [item_id, np.zeros(len(test_item))]
        if return_coefs:
            res.append(np.zeros(len(exog)))
        if return_fitted:
            res.append(np.zeros(len(train_item)))
        return tuple(res)

def ridge_predict(train_df, test_df, return_coefs=False, return_fitted=False):
    train_df = train_df.sort_values(['id', 'date'])
    test_df = test_df.sort_values(['id', 'date'])
    
    item_stats = train_df.groupby('id')['sales'].agg(['mean', 'std', 'max'])
    for df in [train_df, test_df]:
        for stat in ['mean', 'std', 'max']:
            df[f'item_{stat}'] = df['id'].map(item_stats[stat])
    
    items = train_df['id'].unique()
    exog = [c for c in train_df.columns if any(k in c for k in ['week_', 'year_', 'snap_', 'wd_', 'mo_', 'trend', 'lag_', 'roll_', 'std_', 'item_', 'event_', 'has_event', 'log_', 'price_']) 
            and not any(k in c for k in ['event_name', 'event_type'])
            and c not in ['id', 'd', 'sales', 'date', 'item_id', 'store_id', 'cat_id', 'dept_id', 'd_num', 'day_num']]
    
    train_groups = {i: df for i, df in train_df.groupby('id')}
    test_groups = {i: df for i, df in test_df.groupby('id')}
    
    results = Parallel(n_jobs=5)(delayed(fit_predict_item)(i, train_groups[i], test_groups[i], exog, return_coefs, return_fitted) for i in items if i in test_groups)
    
    res_dict = {r[0]: r[1] for r in results}
    test_items = test_df['id'].unique()
    preds = np.concatenate([res_dict[i] for i in test_items])
    
    final_res = [preds]
    if return_coefs:
        coef_dict = {r[0]: r[2] for r in results}
        final_res.append(coef_dict)
        final_res.append(exog)
    if return_fitted:
        fitted_dict = {r[0]: r[3 if return_coefs else 2] for r in results}
        train_items = train_df['id'].unique()
        fitted = np.concatenate([fitted_dict[i] for i in train_items])
        final_res.append(fitted)
        
    return tuple(final_res) if len(final_res) > 1 else final_res[0]

def main():
    train, val, test = load_data()
    
    print("Running standard Ridge forecast, extracting coefficients and fitted values...")
    val_preds, coef_dict, exog, fitted_train = ridge_predict(train, val, return_coefs=True, return_fitted=True)
    test_preds = ridge_predict(pd.concat([train, val]), test)
    
    # Diagnostics
    print("Running diagnostics for Ridge...")
    train_sorted = train.sort_values(['id', 'date'])
    agg_actual = train_sorted.groupby('date')['sales'].sum()
    agg_fitted = train_sorted.assign(fitted=fitted_train).groupby('date')['fitted'].sum()
    run_diagnostics('ridge', agg_actual, agg_fitted, agg_actual.index)
    
    # Aggregate coefficients
    coef_df = pd.DataFrame.from_dict(coef_dict, orient='index', columns=exog)
    interpretation = coef_df.describe().T.reset_index().rename(columns={'index': 'feature'})
    save_interpretation('ridge', interpretation)
    
    val = val.sort_values(['id', 'date'])
    test = test.sort_values(['id', 'date'])
    
    val['sales_hat'] = val_preds
    test['sales_hat'] = test_preds
    
    save_results('ridge', val, test, train)
    
    print("\nStarting 12-month Cross-Validation for Ridge...")
    run_cv('ridge', ridge_predict, n_months=12)

if __name__ == "__main__":
    main()
