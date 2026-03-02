import pandas as pd
import numpy as np
import lightgbm as lgb
from utils import load_data, save_results, run_cv, save_interpretation, run_diagnostics
import warnings

warnings.filterwarnings("ignore")

lgb_params = {
    "boosting_type": "gbdt",
    "objective": "tweedie",
    "metric": "rmse",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "seed": 42,
    "verbose": -1,
    "n_jobs": -1
}

def lightgbm_predict(train_df, test_df, return_importance=False, return_fitted=False):
    features = [
        "item_id", "day", "week", "month_num", "year_num", "weekday_num", "is_weekend",
        "sell_price", "price_norm", "price_mom_day", "price_mom_week", "price_mom_month", "price_mom_year", "price_mom_6m",
        "roll_mean_7", "roll_std_7", "roll_mean_14", "roll_std_14", "roll_mean_21", "roll_std_21", "roll_mean_28", "roll_std_28", "roll_mean_56", "roll_std_56",
        "lag_28", "lag_29", "lag_30", "lag_31", "lag_32", "lag_33", "lag_34", "lag_35", "lag_42", "lag_49", "lag_56",
        "snap_TX"
    ]
    
    cat_feats = ["item_id"]
    for df in [train_df, test_df]:
        for col in cat_feats:
            if col in df.columns and df[col].dtype.name != 'category':
                df[col] = df[col].astype("category")
            
    last_date = train_df['date'].max()
    split_date = last_date - pd.Timedelta(days=27)
    
    train_mask = train_df['date'] < split_date
    val_mask = train_df['date'] >= split_date
    
    X_train, y_train = train_df.loc[train_mask, features], train_df.loc[train_mask, "sales"]
    X_val, y_val = train_df.loc[val_mask, features], train_df.loc[val_mask, "sales"]
    X_test = test_df[features]
    
    train_data = lgb.Dataset(X_train, label=y_train, categorical_feature=cat_feats, free_raw_data=False)
    valid_data = lgb.Dataset(X_val, label=y_val, categorical_feature=cat_feats, free_raw_data=False)
    
    model = lgb.train(
        lgb_params, 
        train_data, 
        num_boost_round=1000,
        valid_sets=[valid_data],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
    )
    
    preds = model.predict(X_test)
    res = [preds.clip(min=0)]
    
    if return_importance:
        importance = pd.DataFrame({'feature': features, 'importance': model.feature_importance(importance_type='gain')})
        res.append(importance)
    if return_fitted:
        fitted = model.predict(train_df[features]).clip(min=0)
        res.append(fitted)
        
    return tuple(res) if len(res) > 1 else res[0]

def main():
    train, val, test = load_data()
    
    # Combine for CV
    full_data = pd.concat([train, val, test], ignore_index=True)
    
    print("Running standard LightGBM forecast, extracting importance and fitted values...")
    val_preds, importance, fitted_train = lightgbm_predict(train, val, return_importance=True, return_fitted=True)
    test_preds = lightgbm_predict(pd.concat([train, val]), test)
    
    # Diagnostics
    print("Running diagnostics for LightGBM...")
    agg_actual = train.groupby('date')['sales'].sum()
    agg_fitted = train.assign(fitted=fitted_train).groupby('date')['fitted'].sum()
    run_diagnostics('lightgbm', agg_actual, agg_fitted, agg_actual.index)
    
    save_interpretation('lightgbm', importance.sort_values('importance', ascending=False))
    
    val = val.sort_values(['id', 'date'])
    test = test.sort_values(['id', 'date'])
    
    val['sales_hat'] = val_preds
    test['sales_hat'] = test_preds
    
    save_results('lightgbm', val, test, train)
    
    print("\nStarting 12-month Cross-Validation for LightGBM...")
    run_cv('lightgbm', lightgbm_predict, n_months=12, full_data_override=full_data)

if __name__ == "__main__":
    main()
