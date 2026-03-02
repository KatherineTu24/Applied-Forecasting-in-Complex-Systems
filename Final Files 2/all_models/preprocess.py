import pandas as pd
import numpy as np
from pathlib import Path
from math import pi
import os

# This is taken from online examples that provide memory reduction for large dataframes, this massively helps with training larger models on multiple cores, as multiple copies of the data are made.
def reduce_mem_usage(df):
    numerics = ["int8", "int16", "int32", "int64", "float16", "float32", "float64"]
    for col in df.columns:
        col_type = df[col].dtype
        if col_type.name in numerics:
            c_min = df[col].min()
            c_max = df[col].max()
            if str(col_type)[:3] == "int":
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                else:
                    df[col] = df[col].astype(np.int64)
            else:
                if c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
        elif col_type.name == 'object' and not any(k in col for k in ['event_name', 'event_type', 'id', 'd', 'item_id', 'store_id', 'cat_id', 'dept_id']):
             df[col] = df[col].astype('category')
    return df

def parse_id(id_series: pd.Series) -> pd.DataFrame:
    parts = id_series.str.rsplit("_", n=3, expand=True)
    item_id = parts[0]
    store_id = parts[1] + "_" + parts[2]
    return pd.DataFrame({
        "id": id_series,
        "item_id": item_id,
        "store_id": store_id,
        "cat_id": item_id.str.split("_").str[0],
        "dept_id": item_id.str.split("_").str[:2].str.join("_"),
    })

def wide_to_long(wide_df: pd.DataFrame, meta_df: pd.DataFrame) -> pd.DataFrame:
    d_cols = [c for c in wide_df.columns if c.startswith("d_")]
    long_df = wide_df.melt(
        id_vars="id",
        value_vars=d_cols,
        var_name="d",
        value_name="sales",
    )
    long_df = long_df.merge(meta_df, on="id", how="left")
    return long_df

def create_fourier_features(df, period, K, col_prefix):
    if col_prefix == 'week':
        t = df['wday'].values
    elif col_prefix == 'year':
        t = pd.to_datetime(df['date']).dt.dayofyear.values
        
    for k in range(1, K + 1):
        df[f'{col_prefix}_sin_{k}'] = np.sin(2 * pi * k * t / period).astype(np.float32)
        df[f'{col_prefix}_cos_{k}'] = np.cos(2 * pi * k * t / period).astype(np.float32)
    return df

def run_full_preprocessing(raw_data_dir="raw_data", output_dir="all_models/data"):
    print("Step 1: Loading raw data and merging...")
    data_dir = Path(raw_data_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    calendar = pd.read_csv(data_dir / "calendar_afcs2025.csv")
    prices = pd.read_csv(data_dir / "sell_prices_afcs2025.csv")
    sales_train = pd.read_csv(data_dir / "sales_train_validation_afcs2025.csv")
    sales_val = pd.read_csv(data_dir / "sales_test_validation_afcs2025.csv")
    sales_test = pd.read_csv(data_dir / "sales_test_evaluation_afcs_2025.csv")

    calendar["date"] = pd.to_datetime(calendar["date"])
    calendar["d"] = ["d_" + str(i) for i in range(1, len(calendar) + 1)]

    train_meta = parse_id(sales_train["id"])
    val_meta = parse_id(sales_val["id"])
    test_meta = parse_id(sales_test["id"])

    train_long = wide_to_long(sales_train, train_meta)
    val_long = wide_to_long(sales_val, val_meta)
    test_long = wide_to_long(sales_test, test_meta)

    def merge_calendar_prices(long_df):
        merged = long_df.merge(calendar, on="d", how="left")
        merged = merged.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
        return merged

    train = merge_calendar_prices(train_long)
    val = merge_calendar_prices(val_long)
    test = merge_calendar_prices(test_long)

    columns_to_keep = ['sales', 'item_id', 'date', 'weekday', 'month', 'year', 'event_name_1', 'sell_price']
    train[columns_to_keep].to_csv(f"{output_dir}/filtered_data.csv", index=False)
    print(f"Saved filtered data for EDA to {output_dir}/filtered_data.csv")

    train.to_csv(f"{output_dir}/train_merged.csv", index=False)
    val.to_csv(f"{output_dir}/val_merged.csv", index=False)
    test.to_csv(f"{output_dir}/test_merged.csv", index=False)
    print(f"Saved merged CSVs to {output_dir}")

    print("Step 2: Feature engineering...")
    full_df = pd.concat([train, val, test], axis=0)
    full_df['date'] = pd.to_datetime(full_df['date'])
    full_df['day_num'] = full_df['d'].str.replace('d_', '').astype(np.int32)
    full_df = full_df.sort_values(['id', 'day_num'])
    
    # 1. Calendar Features
    full_df["day"] = full_df["date"].dt.day.astype(np.int8)
    full_df["week"] = full_df["date"].dt.isocalendar().week.astype(np.int16)
    full_df["month_num"] = full_df["date"].dt.month.astype(np.int8)
    full_df["year_num"] = (full_df["date"].dt.year - full_df["date"].dt.year.min()).astype(np.int8)
    full_df["weekday_num"] = full_df["date"].dt.dayofweek.astype(np.int8)
    full_df["is_weekend"] = (full_df["weekday_num"] >= 5).astype(np.int8)
    
    # 2. Fourier Features
    full_df = create_fourier_features(full_df, 7, 2, 'week')
    full_df = create_fourier_features(full_df, 365.25, 5, 'year')
    
    # 3. Price Features
    full_df['sell_price'] = full_df['sell_price'].fillna(0)
    full_df['log_sell_price'] = np.log1p(full_df['sell_price']).astype(np.float32)
    
    grouped_item = full_df.groupby("item_id", observed=True)
    item_price_max = grouped_item["sell_price"].transform("max")
    full_df["price_norm"] = (full_df["sell_price"] / item_price_max).astype(np.float32)
    full_df["price_mom_day"] = (full_df["sell_price"] / grouped_item["sell_price"].shift(1)).replace([np.inf, -np.inf], np.nan).astype(np.float32)
    full_df["price_mom_week"] = (full_df["sell_price"] / full_df.groupby(["item_id", "week"], observed=True)["sell_price"].transform("mean")).replace([np.inf, -np.inf], np.nan).astype(np.float32)
    full_df["price_mom_month"] = (full_df["sell_price"] / full_df.groupby(["item_id", "month_num"], observed=True)["sell_price"].transform("mean")).replace([np.inf, -np.inf], np.nan).astype(np.float32)
    full_df["price_mom_year"] = (full_df["sell_price"] / full_df.groupby(["item_id", "year_num"], observed=True)["sell_price"].transform("mean")).replace([np.inf, -np.inf], np.nan).astype(np.float32)
    full_df["price_mom_6m"] = (full_df["sell_price"] / grouped_item["sell_price"].transform(lambda s: s.rolling(180, min_periods=30).mean())).replace([np.inf, -np.inf], np.nan).astype(np.float32)
    
    # 4. Event & SNAP Features
    full_df['snap_TX'] = full_df['snap_TX'].fillna(0).astype(np.int8)
    full_df['has_event'] = full_df['event_name_1'].notna().astype(np.int8)
    
    # 5. Trend
    full_df['trend'] = ((full_df['day_num'] - full_df['day_num'].min()) / (full_df['day_num'].max() - full_df['day_num'].min())).astype(np.float32)
    
    print("Creating lags and rolling features...")
    grouped_id = full_df.groupby('id')
    
    # Lags
    lags = list(range(28, 36)) + [42, 49, 56]
    for lag in lags:
        full_df[f'lag_{lag}'] = grouped_id['sales'].shift(lag).astype(np.float32)
    
    # Rolling Windows
    s = grouped_id['sales'].shift(28)
    s_grouped = s.groupby(full_df['id'])
    for win in [7, 14, 21, 28, 56]:
        full_df[f'roll_mean_{win}'] = s_grouped.transform(lambda x: x.rolling(win, min_periods=1).mean()).astype(np.float32)
        full_df[f'roll_std_{win}'] = s_grouped.transform(lambda x: x.rolling(win, min_periods=1).std()).astype(np.float32)
    
    # 7. Item-level statistics (using only training data to avoid leakage)
    print("Creating item-level statistics...")
    train_mask = full_df['day_num'] <= 1913
    item_stats = full_df[train_mask].groupby('id')['sales'].agg(['mean', 'std', 'max']).reset_index()
    item_stats.columns = ['id', 'item_mean', 'item_std', 'item_max']
    full_df = full_df.merge(item_stats, on='id', how='left')
    
    # 8. Weekday and Month Dummies
    full_df = pd.get_dummies(full_df, columns=['weekday', 'month'], prefix=['wd', 'mo'], drop_first=True, dtype=np.int8)
    
    numeric_cols = full_df.select_dtypes(include=[np.number]).columns
    full_df[numeric_cols] = full_df[numeric_cols].fillna(0)
    full_df = reduce_mem_usage(full_df)
    
    # Split and Save
    print(f"Saving processed data to {output_dir}...")
    train_proc = full_df[full_df['day_num'] <= 1913].copy()
    val_proc = full_df[(full_df['day_num'] > 1913) & (full_df['day_num'] <= 1941)].copy()
    test_proc = full_df[full_df['day_num'] > 1941].copy()
    
    train_proc.to_parquet(f"{output_dir}/train_proc.parquet", index=False)
    val_proc.to_parquet(f"{output_dir}/val_proc.parquet", index=False)
    test_proc.to_parquet(f"{output_dir}/test_proc.parquet", index=False)
    print("Preprocessing complete.")

if __name__ == "__main__":
    run_full_preprocessing()
