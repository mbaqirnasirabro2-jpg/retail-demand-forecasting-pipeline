import pandas as pd


def add_time_series_features(
    df: pd.DataFrame,
    sku_col: str = "sku",
    date_col: str = "date",
    target_col: str = "units_sold",
    lags: list[int] | None = None,
    rolling_windows: list[int] | None = None,
) -> pd.DataFrame:
    """Create strictly past-only lag and rolling features per SKU."""
    if lags is None:
        lags = [1, 7, 14]
    if rolling_windows is None:
        rolling_windows = [7, 14]

    data = df.copy()
    data[date_col] = pd.to_datetime(data[date_col])
    data = data.sort_values([sku_col, date_col]).reset_index(drop=True)

    grouped = data.groupby(sku_col, group_keys=False)

    for lag in lags:
        data[f"lag_{lag}"] = grouped[target_col].shift(lag)

    # Shift by 1 day first so today's actual demand never leaks into today's features
    shifted_target = grouped[target_col].shift(1)
    for win in rolling_windows:
        data[f"roll_mean_{win}"] = (
            shifted_target.groupby(data[sku_col])
            .rolling(window=win, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )
        if win == min(rolling_windows):
            data[f"roll_std_{win}"] = (
                shifted_target.groupby(data[sku_col])
                .rolling(window=win, min_periods=2)
                .std()
                .reset_index(level=0, drop=True)
            )

    max_lag = max(lags)
    # Drop initial rows per SKU where lag_1 is missing so evaluation is clean
    data = data.dropna(subset=[f"lag_{max_lag}"]).reset_index(drop=True)
    return data