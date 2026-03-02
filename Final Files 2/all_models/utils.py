import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from statsmodels.graphics.tsaplots import plot_acf
import matplotlib.pyplot as plt

def load_data():
    data_path = 'all_models/data'
    train_file = f'{data_path}/train_proc.parquet'
    val_file = f'{data_path}/val_proc.parquet'
    test_file = f'{data_path}/test_proc.parquet'
    
    if not os.path.exists(train_file):
        print("Processed data not found. Running preprocessing...")
        from preprocess import run_full_preprocessing
        run_full_preprocessing(output_dir=data_path)
        
    train = pd.read_parquet(train_file)
    val = pd.read_parquet(val_file)
    test = pd.read_parquet(test_file)
    
    for df in [train, val, test]:
        df['date'] = pd.to_datetime(df['date'])
        df.sort_values(['id', 'date'], inplace=True)
        
    return train, val, test

def compute_rmse(actual, predicted):
    actual = np.asarray(actual).astype(np.float64)
    predicted = np.asarray(predicted).astype(np.float64)
    return np.sqrt(np.mean((actual - predicted)**2))

def save_results(model_name, val_df, test_df, train_df):
    out_dir = f'all_models/outputs/{model_name}'
    os.makedirs(out_dir, exist_ok=True)
    
    val_df[['id', 'd', 'sales_hat']].to_csv(f'{out_dir}/val_forecasts.csv', index=False)
    test_df[['id', 'd', 'sales_hat']].to_csv(f'{out_dir}/test_forecasts.csv', index=False)
    
    val_rmse = compute_rmse(val_df['sales'], val_df['sales_hat'])
    test_rmse = compute_rmse(test_df['sales'], test_df['sales_hat'])
    
    agg_val = val_df.groupby('d').agg({'sales': 'sum', 'sales_hat': 'sum'})
    agg_test = test_df.groupby('d').agg({'sales': 'sum', 'sales_hat': 'sum'})
    
    agg_val_rmse = compute_rmse(agg_val['sales'], agg_val['sales_hat'])
    agg_test_rmse = compute_rmse(agg_test['sales'], agg_test['sales_hat'])
    
    with open(f'{out_dir}/metrics.txt', 'w') as f:
        f.write(f"Global Val RMSE: {val_rmse:.4f}\n")
        f.write(f"Global Test RMSE: {test_rmse:.4f}\n")
        f.write(f"Aggregate Val RMSE: {agg_val_rmse:.4f}\n")
        f.write(f"Aggregate Test RMSE: {agg_test_rmse:.4f}\n")
    
    print(f"\nResults for {model_name}:")
    print(f"  Global Test RMSE: {test_rmse:.4f}")
    print(f"  Aggregate Test RMSE: {agg_test_rmse:.4f}")
    
    plt.figure(figsize=(12, 6))
    plt.plot(agg_val['sales'].values, label='Val Actual', color='blue')
    plt.plot(agg_val['sales_hat'].values, label='Val Forecast', color='blue', linestyle='--')
    plt.plot(range(len(agg_val), len(agg_val)+len(agg_test)), agg_test['sales'].values, label='Test Actual', color='green')
    plt.plot(range(len(agg_val), len(agg_val)+len(agg_test)), agg_test['sales_hat'].values, label='Test Forecast', color='green', linestyle='--')
    plt.title(f"Aggregate Forecast: {model_name}")
    plt.legend()
    plt.savefig(f'{out_dir}/forecast_plot.png')
    plt.close()

def run_cv(model_name, predict_func, n_months=12, full_data_override=None):
    train, val, test = load_data()
    if full_data_override is not None:
        full_data = full_data_override
    else:
        full_data = pd.concat([train, val])
        
    # Safety check: ensure evaluation month (test set) is excluded
    full_data = full_data[full_data['date'] < test['date'].min()].copy()
    full_data['date'] = pd.to_datetime(full_data['date'])
    
    full_data.sort_values(['id', 'date'], inplace=True)
    
    unique_dates = sorted(full_data['date'].unique())
    
    cv_results = []
    metrics = []
    
    out_dir = f'all_models/outputs/{model_name}'
    os.makedirs(out_dir, exist_ok=True)

    for fold in range(n_months):
        end_date = unique_dates[len(unique_dates) - (fold * 28) - 1]
        start_date = unique_dates[len(unique_dates) - ((fold + 1) * 28)]
        
        print(f"CV Fold {fold+1}/{n_months}: {start_date.date()} to {end_date.date()}")
        
        train_cv = full_data[full_data['date'] < start_date].copy()
        test_cv = full_data[(full_data['date'] >= start_date) & (full_data['date'] <= end_date)].copy()
        
        preds = predict_func(train_cv, test_cv)
        
        fold_df = test_cv[['id', 'date', 'sales']].copy()
        fold_df['sales_hat'] = preds
        fold_df['fold'] = fold
        cv_results.append(fold_df)
        
        rmse = compute_rmse(fold_df['sales'], fold_df['sales_hat'])
        agg_f = fold_df.groupby('date').agg({'sales': 'sum', 'sales_hat': 'sum'})
        agg_rmse = compute_rmse(agg_f['sales'], agg_f['sales_hat'])
        metrics.append({'fold': fold, 'rmse': rmse, 'agg_rmse': agg_rmse})
        
    all_cv = pd.concat(cv_results)
    all_cv.to_csv(f'{out_dir}/cv_results.csv', index=False)
    pd.DataFrame(metrics).to_csv(f'{out_dir}/cv_metrics.csv', index=False)
    
    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    axes = axes.flatten()
    for i, fold in enumerate(reversed(range(n_months))):
        f_df = all_cv[all_cv['fold'] == fold]
        agg_f = f_df.groupby('date').agg({'sales': 'sum', 'sales_hat': 'sum'}).sort_index()
        
        axes[i].plot(agg_f.index, agg_f['sales'], label='Actual')
        axes[i].plot(agg_f.index, agg_f['sales_hat'], label='Pred', linestyle='--')
        axes[i].set_title(f"Fold {fold} (Agg RMSE: {metrics[fold]['agg_rmse']:.0f})")
        axes[i].tick_params(axis='x', rotation=45)
        
    plt.tight_layout()
    plt.savefig(f'{out_dir}/cv_grid.png')
    plt.close()
    
    stitched = all_cv.groupby('date').agg({'sales': 'sum', 'sales_hat': 'sum'}).sort_index()
    plt.figure(figsize=(15, 7))
    plt.plot(stitched.index, stitched['sales'], label='Actual')
    plt.plot(stitched.index, stitched['sales_hat'], label='Pred', linestyle='--')
    plt.title(f"Stitched 12-Month CV: {model_name}")
    plt.legend()
    plt.savefig(f'{out_dir}/cv_stitched.png')
    plt.close()
    
    print(f"CV completed for {model_name}. Results in {out_dir}")

def save_interpretation(model_name, df_params):
    import os
    out_dir = f'all_models/outputs/{model_name}'
    os.makedirs(out_dir, exist_ok=True)
    df_params.to_csv(f'{out_dir}/parameter_interpretation.csv', index=False)
    print(f"Saved parameter interpretation to {out_dir}/parameter_interpretation.csv")

# R like residuals plots
def run_diagnostics(model_name, actual, fitted, dates):
    residuals = actual - fitted
    out_dir = f'all_models/outputs/{model_name}'
    os.makedirs(out_dir, exist_ok=True)
    
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 2)
    
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(dates, residuals, color='gray', alpha=0.7)
    ax1.axhline(0, color='red', linestyle='--')
    ax1.set_title(f'Residuals from {model_name}')
    ax1.set_ylabel('Residual')
    
    ax2 = fig.add_subplot(gs[1, 0])
    res_clean = residuals.fillna(0)
    from statsmodels.tsa.stattools import acf
    acf_vals = acf(res_clean, nlags=5)
    print(f"ACF for {model_name} (lags 1-5): {acf_vals[1:]}")
    plot_acf(res_clean, ax=ax2, lags=40, zero=False)
    ax2.set_title('ACF of Residuals')
    
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.hist(residuals.dropna(), bins=50, color='skyblue', edgecolor='black')
    ax3.set_title('Histogram of Residuals')
    ax3.set_xlabel('Residual')
    
    plt.tight_layout()
    plt.savefig(f'{out_dir}/diagnostics.png')
    plt.close()
    print(f"Saved diagnostics plots to {out_dir}/diagnostics.png")
