#!/usr/bin/env python3
import argparse, json, os, re
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor

PERCENT_PATTERN = re.compile(r"([A-Za-z][A-Za-z\s\.\-'/&]+)\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)\s*%?")
ZIP_COL_CANDIDATES = ["ZIP Code", "Zip", "ZIP", "zip_code", "zipcode"]
BEDROOM_SCALE_RENAMES = {
    "1 Bedroom Scaled from avg": "bedroom_1_scale_from_avg",
    "2 Bedroom Scaled from avg": "bedroom_2_scale_from_avg",
    "3 Bedroom Scaled from avg": "bedroom_3_scale_from_avg",
    "4 Bedroom Scaled from avg": "bedroom_4_scale_from_avg",
    "5 Bedroom Scaled from avg": "bedroom_5_scale_from_avg",
}
YEAR_EXTRA_RENAMES = {
    **BEDROOM_SCALE_RENAMES,
    "San Diego Crime Rate by Year (per 1,000 residents)": "crime_rate_per_1000",
    "Rate": "mortgage_rate",
}
SQFT_RENAMES = {
    "Small homes: 1,000 – 1,500 sq ft": "small_home_price_1000_1500_sqft",
    "Typical family homes: 1,500 – 2,500 sq ft": "typical_family_home_price_1500_2500_sqft",
    "Larger homes: 2,500+ sq ft": "large_home_price_2500_plus_sqft",
}
DROP_RAW_TEXT_COLS = {
    "Gender ( M / F )",
    "Race ( White / Black / Hispanic / Asian / Hawaiian / Native / Other )",
    "Race ( White / Black / Hispanic / Asian / Hawaiian / Native / Other ) ",
}


def fmt_money(x: float) -> str:
    try:
        return f"${float(x):,.2f}"
    except Exception:
        return "n/a"


def _safe_colname(name: str) -> str:
    s = str(name).strip().lower()
    s = re.sub(r"[^\w]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def find_zip_col(df: pd.DataFrame) -> Optional[str]:
    for c in ZIP_COL_CANDIDATES:
        if c in df.columns:
            return c
    return None


def parse_percent_string(cell: str) -> Dict[str, float]:
    if not isinstance(cell, str):
        return {}
    text = cell.strip()
    if not text:
        return {}
    text = text.replace("(", " ").replace(")", " ").replace("/", " ").replace(",", " ")
    text = re.sub(r"\s+", " ", text)
    out: Dict[str, float] = {}
    for label, value in PERCENT_PATTERN.findall(text):
        try:
            out[_safe_colname(label)] = float(value)
        except ValueError:
            pass
    return out


def expand_percent_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    created: List[str] = []
    df2 = df.copy()
    for col in [c for c in df2.columns if df2[c].dtype == object]:
        sample = df2[col].dropna().astype(str).head(20).tolist()
        if not sample:
            continue
        if not any("%" in s and PERCENT_PATTERN.search(s) for s in sample):
            continue
        parsed_rows = df2[col].astype(str).apply(parse_percent_string)
        keys = sorted({k for d in parsed_rows for k in d.keys()})
        if len(keys) < 2:
            continue
        for k in keys:
            new_col = f"{_safe_colname(col)}__{k}"
            df2[new_col] = parsed_rows.apply(lambda d: d.get(k, np.nan))
            created.append(new_col)
        df2.drop(columns=[col], inplace=True)
    return df2, created


def clean_dataframe(df: pd.DataFrame, target: str) -> pd.DataFrame:
    df2 = df.copy()
    df2.columns = [str(c).strip() for c in df2.columns]
    df2 = df2.dropna(axis=0, how="all")
    for c in list(DROP_RAW_TEXT_COLS):
        if c in df2.columns:
            df2.drop(columns=[c], inplace=True)
    if target not in df2.columns:
        raise ValueError(f"Target column '{target}' not found. Available columns: {list(df2.columns)}")
    df2[target] = (
        df2[target].astype(str).str.replace("$", "", regex=False).str.replace(",", "", regex=False).str.strip()
    )
    df2[target] = pd.to_numeric(df2[target], errors="coerce")
    df2 = df2.dropna(subset=[target])
    df2 = df2[df2[target] > 0].copy()
    return df2


def load_main_years(path: str, target: str) -> pd.DataFrame:
    all_sheets = pd.read_excel(path, sheet_name=None)
    frames: List[pd.DataFrame] = []
    for sname, sdf in all_sheets.items():
        m = re.search(r"\b(19|20)\d{2}\b", str(sname))
        if not m:
            continue
        year = int(m.group())
        sdf = clean_dataframe(sdf, target)
        if target in sdf.columns:
            usable_count = int(pd.to_numeric(sdf[target], errors="coerce").notna().sum())
        else:
            usable_count = 0
        if usable_count < 10:
            continue
        sdf["year"] = year
        frames.append(sdf)
    if not frames:
        raise ValueError("No usable year sheets found in main workbook.")
    df = pd.concat(frames, ignore_index=True)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype(int)
    zip_col = find_zip_col(df)
    if zip_col and zip_col != "ZIP Code":
        df = df.rename(columns={zip_col: "ZIP Code"})
    if "ZIP Code" in df.columns:
        df["ZIP Code"] = df["ZIP Code"].astype(str).str.strip()
    return df


def load_year_level_extra(path: str) -> Tuple[pd.DataFrame, List[str]]:
    all_sheets = pd.read_excel(path, sheet_name=None)
    merged: Optional[pd.DataFrame] = None
    for _, sdf in all_sheets.items():
        if sdf is None or sdf.empty:
            continue
        sdf = sdf.copy()
        sdf.columns = [str(c).strip() for c in sdf.columns]
        year_col = next((c for c in sdf.columns if str(c).strip().lower() == 'year'), None)
        if year_col is None:
            continue
        sdf = sdf[[year_col] + [c for c in sdf.columns if c != year_col]].copy()
        sdf[year_col] = pd.to_numeric(sdf[year_col], errors='coerce')
        sdf = sdf.dropna(subset=[year_col]).copy()
        sdf[year_col] = sdf[year_col].astype(int)
        rename_map = {year_col: 'year'}
        for c in sdf.columns:
            if c == year_col:
                continue
            rename_map[c] = YEAR_EXTRA_RENAMES.get(c, _safe_colname(c))
        sdf = sdf.rename(columns=rename_map)
        for c in sdf.columns:
            if c != 'year':
                sdf[c] = pd.to_numeric(sdf[c], errors='coerce')
        merged = sdf if merged is None else merged.merge(sdf, on='year', how='outer')
    if merged is None or merged.empty:
        raise ValueError('No usable year-level supplemental features found.')
    merged = merged.sort_values('year').drop_duplicates(subset=['year']).reset_index(drop=True)
    features = [c for c in merged.columns if c != 'year']
    return merged, features


def load_sqft_zip_year(path: str) -> Tuple[pd.DataFrame, List[str]]:
    all_sheets = pd.read_excel(path, sheet_name=None)
    frames: List[pd.DataFrame] = []
    for sname, sdf in all_sheets.items():
        m = re.search(r"\b(19|20)\d{2}\b", str(sname))
        if not m:
            continue
        year = int(m.group())
        sdf = sdf.copy()
        sdf.columns = [str(c).strip() for c in sdf.columns]
        zip_col = find_zip_col(sdf)
        if zip_col is None:
            continue
        rename_map = {zip_col: 'ZIP Code'}
        for c in sdf.columns:
            if c == zip_col:
                continue
            rename_map[c] = SQFT_RENAMES.get(c, _safe_colname(c))
        sdf = sdf.rename(columns=rename_map)
        sdf['ZIP Code'] = sdf['ZIP Code'].astype(str).str.strip()
        sdf['year'] = year
        for c in sdf.columns:
            if c not in {'ZIP Code', 'year'}:
                sdf[c] = pd.to_numeric(sdf[c], errors='coerce')
        frames.append(sdf)
    if not frames:
        raise ValueError('No usable square-footage workbook rows found.')
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values(['ZIP Code', 'year']).drop_duplicates(subset=['ZIP Code', 'year']).reset_index(drop=True)
    features = [c for c in merged.columns if c not in {'ZIP Code', 'year'}]
    return merged, features


def add_time_features(df: pd.DataFrame, target: str, time_col: str = 'year') -> pd.DataFrame:
    df2 = df.copy()
    zip_col = find_zip_col(df2)
    if zip_col is None:
        return df2
    df2[zip_col] = df2[zip_col].astype(str)
    df2 = df2.sort_values([zip_col, time_col]).copy()
    t = _safe_colname(target)
    df2[f'{t}_lag1'] = df2.groupby(zip_col)[target].shift(1)
    df2[f'{t}_lag2'] = df2.groupby(zip_col)[target].shift(2)
    df2[f'{t}_lag3'] = df2.groupby(zip_col)[target].shift(3)
    df2[f'{t}_rolling3_mean'] = (
        df2.groupby(zip_col)[target].shift(1).rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    )
    lag1 = df2[f'{t}_lag1']
    df2[f'{t}_yoy_delta'] = df2[target] - lag1
    df2[f'{t}_yoy_pct'] = np.where(lag1.notna() & (lag1 != 0), (df2[target]-lag1)/lag1, np.nan)
    return df2


def drop_sparse_columns(df: pd.DataFrame, keep_cols: List[str], missing_thresh: float = 0.98) -> Tuple[pd.DataFrame, List[str]]:
    df2 = df.copy()
    dropped = []
    for c in list(df2.columns):
        if c in keep_cols:
            continue
        frac_missing = float(df2[c].isna().mean())
        if frac_missing >= missing_thresh:
            df2.drop(columns=[c], inplace=True)
            dropped.append(c)
    return df2, dropped


def prepare_modeling_dataframe(data_path: str, extra_data_path: str, sqft_data_path: str, target: str) -> Tuple[pd.DataFrame, List[str], List[str]]:
    df = load_main_years(data_path, target)
    year_extra, year_features = load_year_level_extra(extra_data_path)
    sqft_extra, sqft_features = load_sqft_zip_year(sqft_data_path)
    df = df.merge(year_extra, on='year', how='left')
    df = df.merge(sqft_extra, on=['ZIP Code','year'], how='left')
    df, created_percent_cols = expand_percent_columns(df)
    df = add_time_features(df, target_col:=target, time_col='year')
    keep_cols = ['ZIP Code', 'year', target]
    df, dropped_sparse = drop_sparse_columns(df, keep_cols=keep_cols, missing_thresh=0.98)
    feature_cols = [c for c in df.columns if c != target]
    return df, sorted(set(year_features + sqft_features + created_percent_cols)), dropped_sparse


def build_preprocessor(X: pd.DataFrame) -> Tuple[ColumnTransformer, List[str], List[str]]:
    # Drop all-empty columns for this fold.
    X = X.dropna(axis=1, how='all').copy()
    numeric_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    try:
        ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown='ignore', sparse=False)
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', Pipeline([('imputer', SimpleImputer(strategy='median'))]), numeric_cols),
            ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', ohe)]), categorical_cols),
        ],
        remainder='drop', sparse_threshold=0.0,
    )
    return preprocessor, numeric_cols, categorical_cols


def make_pipeline(X_train: pd.DataFrame) -> Tuple[Pipeline, List[str], List[str], List[str]]:
    X_local = X_train.dropna(axis=1, how='all').copy()
    dropped_all_empty = [c for c in X_train.columns if c not in X_local.columns]
    preprocessor, num_cols, cat_cols = build_preprocessor(X_local)
    base_model = HistGradientBoostingRegressor(
        learning_rate=0.05,
        max_iter=250,
        max_depth=4,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=0.05,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42,
    )
    reg = TransformedTargetRegressor(regressor=base_model, func=np.log1p, inverse_func=np.expm1)
    pipe = Pipeline([('preprocess', preprocessor), ('model', reg)])
    return pipe, num_cols, cat_cols, dropped_all_empty


def compute_naive_baseline(df_all: pd.DataFrame, target: str, test_years: List[int], time_col: str='year') -> Dict[str, float]:
    df = df_all.copy()
    zip_col = find_zip_col(df)
    if zip_col is None:
        return {'n_baseline_rows': 0}
    df[zip_col] = df[zip_col].astype(str)
    df = df.sort_values([zip_col, time_col])
    df['naive_pred'] = df.groupby(zip_col)[target].shift(1)
    eval_df = df[df[time_col].isin(test_years)].dropna(subset=['naive_pred', target]).copy()
    if eval_df.empty:
        return {'n_baseline_rows': 0}
    y_true = eval_df[target].to_numpy()
    y_pred = eval_df['naive_pred'].to_numpy()
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    r2 = r2_score(y_true, y_pred)
    denom = float(np.mean(y_true)) if float(np.mean(y_true)) != 0 else np.nan
    mae_pct = float(mae/denom*100.0) if denom and not np.isnan(denom) else np.nan
    return {
        'baseline_mae': float(mae), 'baseline_rmse': float(rmse), 'baseline_r2': float(r2),
        'baseline_mae_pct': None if np.isnan(mae_pct) else float(mae_pct), 'n_baseline_rows': int(len(eval_df))
    }


def get_walk_forward_test_years(df: pd.DataFrame, holdout_years: int, time_col: str='year') -> List[int]:
    years = sorted(df[time_col].dropna().unique())
    if len(years) <= holdout_years:
        raise ValueError(f'Not enough years for holdout_years={holdout_years}. Found years: {years}')
    return [int(y) for y in years[-holdout_years:]]


def eval_walk_forward(df: pd.DataFrame, target: str, holdout_years: int, time_col: str='year'):
    test_years = get_walk_forward_test_years(df, holdout_years, time_col)
    y_true_all, y_pred_all = [], []
    per_year, dropped_all_empty_union = [], set()
    last_pipe = None
    last_num_cols, last_cat_cols = [], []
    for test_year in test_years:
        train_df = df[df[time_col] < test_year].copy()
        test_df = df[df[time_col] == test_year].copy()
        if train_df.empty or test_df.empty:
            continue
        y_train = train_df[target].copy()
        X_train = train_df.drop(columns=[target]).copy()
        pipe, num_cols, cat_cols, dropped_all_empty = make_pipeline(X_train)
        dropped_all_empty_union.update(dropped_all_empty)
        X_train = X_train.drop(columns=dropped_all_empty, errors='ignore')
        X_test = test_df.drop(columns=[target] + list(dropped_all_empty), errors='ignore').copy()
        y_test = test_df[target].copy()
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        y_true_all.extend(y_test.tolist())
        y_pred_all.extend(preds.tolist())
        mae = mean_absolute_error(y_test, preds)
        rmse = mean_squared_error(y_test, preds) ** 0.5
        r2 = r2_score(y_test, preds)
        denom = float(np.mean(y_test)) if float(np.mean(y_test)) != 0 else np.nan
        mae_pct = float(mae/denom*100.0) if denom and not np.isnan(denom) else np.nan
        per_year.append({'test_year': int(test_year), 'n_train': int(len(train_df)), 'n_test': int(len(test_df)),
                         'test_mae': float(mae), 'test_rmse': float(rmse), 'test_r2': float(r2),
                         'test_mae_pct': None if np.isnan(mae_pct) else float(mae_pct)})
        last_pipe = pipe
        last_num_cols, last_cat_cols = num_cols, cat_cols
    if not y_true_all:
        raise ValueError('Walk-forward evaluation produced no usable folds.')
    y_true_arr = np.asarray(y_true_all, dtype=float)
    y_pred_arr = np.asarray(y_pred_all, dtype=float)
    overall_mae = mean_absolute_error(y_true_arr, y_pred_arr)
    overall_rmse = mean_squared_error(y_true_arr, y_pred_arr) ** 0.5
    overall_r2 = r2_score(y_true_arr, y_pred_arr)
    denom = float(np.mean(y_true_arr)) if float(np.mean(y_true_arr)) != 0 else np.nan
    overall_mae_pct = float(overall_mae/denom*100.0) if denom and not np.isnan(denom) else np.nan
    overall = {
        'test_mae': float(overall_mae), 'test_rmse': float(overall_rmse), 'test_r2': float(overall_r2),
        'test_mae_pct': None if np.isnan(overall_mae_pct) else float(overall_mae_pct),
        'n_test_total': int(len(y_true_arr)), 'evaluation_strategy': 'walk_forward_one_year_ahead',
        'test_years': [int(y) for y in test_years], 'dropped_all_empty_columns': sorted(dropped_all_empty_union),
    }
    return overall, per_year, last_pipe, last_num_cols, last_cat_cols, test_years


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--extra_data', required=True)
    ap.add_argument('--sqft_data', required=True)
    ap.add_argument('--target', required=True)
    ap.add_argument('--mode', default='train', choices=['train'])
    ap.add_argument('--model', default='gbdt', choices=['gbdt','all'])
    ap.add_argument('--holdout_years', type=int, default=10)
    ap.add_argument('--out_dir', default='artifacts')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df, extra_feature_cols, dropped_sparse = prepare_modeling_dataframe(
        args.data, args.extra_data, args.sqft_data, args.target
    )
    test_years = get_walk_forward_test_years(df, args.holdout_years)
    naive = compute_naive_baseline(df, args.target, test_years)
    overall, per_year, fitted_pipe, num_cols, cat_cols, test_years_used = eval_walk_forward(df, args.target, args.holdout_years)

    run_time = datetime.now().strftime('%Y%m%d_%H%M%S')
    metrics = {
        'model': 'gbdt', 'target': args.target, 'n_rows': int(len(df)),
        'years_min': int(df['year'].min()), 'years_max': int(df['year'].max()),
        'holdout_years': int(args.holdout_years), 'test_years': test_years_used,
        'numeric_cols': num_cols, 'categorical_cols': cat_cols,
        'extra_feature_cols': extra_feature_cols, 'dropped_sparse_columns': dropped_sparse,
        'walk_forward': overall, 'walk_forward_per_year': per_year,
        'naive_baseline': naive, 'timestamp': run_time,
    }
    joblib.dump(fitted_pipe, os.path.join(args.out_dir, f'gbdt_model_{run_time}.joblib'))
    with open(os.path.join(args.out_dir, f'gbdt_metrics_{run_time}.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    print('[info] using files:', os.path.basename(args.data), '+', os.path.basename(args.extra_data), '+', os.path.basename(args.sqft_data))
    print('[info] walk-forward test years:', ', '.join(str(y) for y in test_years_used))
    if dropped_sparse:
        print('[info] dropped very sparse columns:', ', '.join(dropped_sparse[:10]) + (' ...' if len(dropped_sparse) > 10 else ''))
    print('\n=== GBDT ===')
    mae_pct = overall.get('test_mae_pct')
    mae_pct_str = f'{mae_pct:.2f}%' if isinstance(mae_pct, (int, float)) and mae_pct is not None else 'n/a'
    print(f"MAE={fmt_money(overall['test_mae'])}  RMSE={fmt_money(overall['test_rmse'])}  R2={overall['test_r2']:.3f}  MAE%={mae_pct_str}")
    print('\nPer-year walk-forward errors:')
    for row in per_year:
        pct = row.get('test_mae_pct')
        pct_str = f"{pct:.2f}%" if isinstance(pct, (int,float)) and pct is not None else 'n/a'
        print(f"  {row['test_year']}: MAE={fmt_money(row['test_mae'])}  RMSE={fmt_money(row['test_rmse'])}  R2={row['test_r2']:.3f}  MAE%={pct_str}")
    if naive.get('n_baseline_rows',0) > 0:
        b_pct = naive.get('baseline_mae_pct')
        b_pct_str = f'{b_pct:.2f}%' if isinstance(b_pct,(int,float)) and b_pct is not None else 'n/a'
        print(f"\nNaïve baseline: MAE={fmt_money(naive['baseline_mae'])}  RMSE={fmt_money(naive['baseline_rmse'])}  R2={naive['baseline_r2']:.3f}  MAE%={b_pct_str}")

if __name__ == '__main__':
    main()
