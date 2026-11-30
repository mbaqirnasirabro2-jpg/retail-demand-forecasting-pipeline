from pathlib import Path
import numpy as np
import pandas as pd


def generate_retail_data(n_days: int = 365, seed: int = 42) -> pd.DataFrame:
    """Generate realistic multi-SKU daily retail sales data."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start="2025-01-01", periods=n_days, freq="D")

    skus = [
        ("SKU_101", "Beverages", 4.5, 45.0),
        ("SKU_102", "Snacks", 3.0, 60.0),
        ("SKU_103", "Home_Care", 8.5, 25.0),
        ("SKU_104", "Personal_Care", 6.0, 35.0),
    ]

    rows = []
    for idx, dt in enumerate(dates):
        dow = dt.dayofweek
        doy = dt.dayofyear
        is_weekend = int(dow in (4, 5, 6))
        weekly_boost = 1.25 if is_weekend else 1.0
        annual_wave = 1.0 + 0.18 * np.sin(2 * np.pi * doy / 365.25)

        for sku, category, base_price, base_demand in skus:
            is_promo = int(rng.random() < 0.14)
            promo_boost = 1.35 if is_promo else 1.0
            price = round(base_price * (0.88 if is_promo else 1.0), 2)

            noise = rng.normal(loc=0.0, scale=4.0)
            demand = max(
                1.0,
                base_demand * weekly_boost * annual_wave * promo_boost + noise,
            )

            rows.append(
                {
                    "date": dt,
                    "sku": sku,
                    "category": category,
                    "day_of_week": dow,
                    "day_of_year": doy,
                    "is_weekend": is_weekend,
                    "is_promo": is_promo,
                    "unit_price": price,
                    "units_sold": round(demand, 1),
                }
            )

    df = pd.DataFrame(rows).sort_values(["sku", "date"]).reset_index(drop=True)

    # Inject realistic missing values in unit_price and units_sold to test pipeline imputation
    missing_price_idx = rng.choice(df.index, size=max(1, len(df) // 80), replace=False)
    df.loc[missing_price_idx, "unit_price"] = np.nan

    return df


def save_retail_data(df: pd.DataFrame, output_csv: str) -> Path:
    path = Path(output_csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path