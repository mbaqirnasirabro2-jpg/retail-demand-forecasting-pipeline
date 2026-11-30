from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    return {"mae": round(mae, 2), "rmse": round(rmse, 2)}


def save_predictions_and_chart(
    test_df: pd.DataFrame,
    preds: np.ndarray,
    target_col: str,
    predictions_csv: str,
    chart_path: str,
) -> None:
    out_df = test_df[["date", "sku", "category", target_col, "lag_1"]].copy()
    out_df["predicted_units"] = np.round(preds, 2)
    out_df["abs_error"] = np.round(np.abs(out_df[target_col] - out_df["predicted_units"]), 2)

    pred_file = Path(predictions_csv)
    pred_file.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(pred_file, index=False)

    daily_summary = (
        out_df.groupby("date", as_index=False)[[target_col, "predicted_units"]].sum()
    )

    fig_file = Path(chart_path)
    fig_file.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 4.5))
    plt.plot(daily_summary["date"], daily_summary[target_col], label="Actual Total Demand", linewidth=2)
    plt.plot(daily_summary["date"], daily_summary["predicted_units"], label="Forecasted Demand", linestyle="--", linewidth=2)
    plt.title("Test Period: Actual vs. Forecasted Daily Retail Demand (All SKUs)")
    plt.xlabel("Date")
    plt.ylabel("Units Sold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_file, dpi=150)
    plt.close()