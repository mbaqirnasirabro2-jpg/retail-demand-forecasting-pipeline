# Retail Demand Forecasting Pipeline

An end-to-end, leakage-safe **Python & Scikit-Learn** time-series forecasting pipeline for daily multi-SKU retail demand.

## Key Engineering Highlights
- **Leakage-Safe Feature Engineering (`src/features.py`):** Computes past-only lag features (`lag_1`, `lag_7`, `lag_14`) and shifted rolling statistics per SKU so future observations never leak into training features.
- **Modular Preprocessing & Modeling (`src/pipeline.py`):** Uses `ColumnTransformer` with separate `Pipeline` branches for numerical (`SimpleImputer(median)` + `StandardScaler`) and categorical (`SimpleImputer(most_frequent)` + `OneHotEncoder`) features paired with `HistGradientBoostingRegressor`.
- **Chronological Validation:** Evaluates with expanding-window `TimeSeriesSplit` cross-validation and a strict date-based holdout split (`test_days = 30`).

# Retail Demand Forecasting Pipeline

An end-to-end, leakage-safe **Python & Scikit-Learn** time-series forecasting pipeline for daily multi-SKU retail demand.

## Key Engineering Highlights
- **Leakage-Safe Feature Engineering (`src/features.py`):** Computes past-only lag features (`lag_1`, `lag_7`, `lag_14`) and shifted rolling statistics per SKU so future observations never leak into training features.
- **Modular Preprocessing & Modeling (`src/pipeline.py`):** Uses `ColumnTransformer` with separate `Pipeline` branches for numerical (`SimpleImputer(median)` + `StandardScaler`) and categorical (`SimpleImputer(most_frequent)` + `OneHotEncoder`) features paired with `HistGradientBoostingRegressor`.
- **Chronological Validation:** Evaluates with expanding-window `TimeSeriesSplit` cross-validation and a strict date-based holdout split (`test_days = 30`).

## How to Run Locally
```bash
pip install -r requirements.txt
python run_pipeline.py