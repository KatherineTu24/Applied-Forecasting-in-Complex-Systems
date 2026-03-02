import itertools
import pandas as pd
import numpy as np
import os

def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def load_cv_merged(model_paths):
    merged = None
    for model_name, path in model_paths.items():
        df = pd.read_csv(path)
        df = df.rename(columns={'sales_hat': f'pred_{model_name}'})
        if merged is None:
            merged = df[['id', 'date', 'sales', f'pred_{model_name}']]
        else:
            merged = merged.merge(df[['id', 'date', f'pred_{model_name}']], on=['id', 'date'], how='inner')
    return merged

def load_test_merged(truth_path, model_paths):
    truth = pd.read_csv(truth_path)
    merged = truth[['id', 'd', 'sales']].copy()
    for model_name, path in model_paths.items():
        pred = pd.read_csv(path)
        pred = pred.rename(columns={'sales_hat': f'pred_{model_name}'})
        merged = merged.merge(pred[['id', 'd', f'pred_{model_name}']], on=['id', 'd'], how='inner')
    return merged

def best_combo_on_cv(cv_model_paths):
    merged_cv = load_cv_merged(cv_model_paths)
    y_true = merged_cv['sales'].to_numpy(dtype=float)

    model_names = list(cv_model_paths.keys())
    best = None
    all_results = []

    print("\nEvaluating all combinations on 12-month CV data...")
    for r in range(1, len(model_names) + 1):
        for combo in itertools.combinations(model_names, r):
            cols = [f"pred_{m}" for m in combo]
            y_pred = merged_cv[cols].mean(axis=1).to_numpy(dtype=float)
            score = rmse(y_true, y_pred)
            all_results.append((combo, score))
            if best is None or score < best[1]:
                best = (combo, score)

    all_results.sort(key=lambda x: x[1])
    print("\nCV RMSE: ALL MODEL COMBINATIONS:")
    for combo, score in all_results:
        print(f"{' + '.join(combo):70s}  RMSE = {score:.6f}")

    return best

def evaluate_on_test(test_truth, test_model_paths, combo):
    merged_test = load_test_merged(test_truth, test_model_paths)
    y_true = merged_test['sales'].to_numpy(dtype=float)

    cols = [f"pred_{m}" for m in combo]
    y_pred = merged_test[cols].mean(axis=1).to_numpy(dtype=float)
    
    # Save detailed long-form results
    output = merged_test[['id', 'd', 'sales'] + cols].copy()
    output["ensemble_pred"] = y_pred
    output.to_csv("all_models/outputs/test_best_ensemble_predictions.csv", index=False)
    
    submission = output[['id', 'd', 'ensemble_pred']].copy()
    d_to_f = {f"d_{1942 + i}": f"F{i+1}" for i in range(28)}
    submission['d'] = submission['d'].map(d_to_f)
    
    submission_wide = submission.pivot(index='id', columns='d', values='ensemble_pred').reset_index()
    
    # Ensure columns are in order F1, F2, ..., F28
    f_cols = [f"F{i+1}" for i in range(28)]
    submission_wide = submission_wide[['id'] + f_cols]
    
    submission_wide.to_csv("all_models/outputs/submission.csv", index=False)
    print("Submission file saved to all_models/outputs/submission.csv")
    
    test_rmse = rmse(y_true, y_pred)
    return test_rmse

def main():
    models = ["snaive_7", "snaive_365", "ridge", "lightgbm", "prophet"]
    
    cv_paths = {m: f"all_models/outputs/{m}/cv_results.csv" for m in models}
    test_paths = {m: f"all_models/outputs/{m}/test_forecasts.csv" for m in models}
    test_truth = "all_models/data/test_merged.csv"

    # Check if files exist
    for m in models[:]:
        if not os.path.exists(cv_paths[m]) or not os.path.exists(test_paths[m]):
            print(f"Warning: Results missing for {m}")
            if m in cv_paths: del cv_paths[m]
            if m in test_paths: del test_paths[m]

    # pick best on CV
    best_combo, best_cv_score = best_combo_on_cv(cv_paths)
    print("\nBEST COMBINATION (chosen on 12-month CV)")
    print("Combo:", " + ".join(best_combo))
    print(f"CV RMSE: {best_cv_score:.6f}")

    # Generate submission for the best combo
    test_rmse = evaluate_on_test(test_truth, test_paths, best_combo)
    print("\nEVALUATION ON TEST (using the CV-selected combo)")
    print(f"Test RMSE: {test_rmse:.6f}")

if __name__ == "__main__":
    main()
