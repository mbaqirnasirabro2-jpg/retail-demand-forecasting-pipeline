import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_forecast_pipeline(
    num_cols: list[str],
    cat_cols: list[str],
    max_iter: int = 120,
    random_state: int = 42,
) -> Pipeline:
    """Build leakage-safe preprocessing and regression pipeline."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )

    model = HistGradientBoostingRegressor(
        max_iter=max_iter,
        learning_rate=0.06,
        max_depth=6,
        random_state=random_state,
    )

    return Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", model),
        ]
    )


def chronological_split(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "units_sold",
    date_col: str = "date",
    test_days: int = 30,
):
    """Split strictly by date so future rows never appear in training."""
    ordered = df.sort_values([date_col, "sku"]).reset_index(drop=True)
    unique_dates = ordered[date_col].sort_values().unique()
    cutoff_date = unique_dates[-test_days]

    train_df = ordered[ordered[date_col] < cutoff_date].copy()
    test_df = ordered[ordered[date_col] >= cutoff_date].copy()

    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]

    return train_df, test_df, X_train, y_train, X_test, y_test


def evaluate_time_series_cv(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 4,
) -> float:
    """Run expanding-window TimeSeriesSplit CV and return mean MAE."""
    from sklearn.metrics import mean_absolute_error

    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = []
    for tr_idx, val_idx in tscv.split(X_train):
        fold_X_tr, fold_y_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
        fold_X_val, fold_y_val = X_train.iloc[val_idx], y_train.iloc[val_idx]

        pipeline.fit(fold_X_tr, fold_y_tr)
        preds = pipeline.predict(fold_X_val)
        scores.append(mean_absolute_error(fold_y_val, preds))

    return float(sum(scores) / len(scores))