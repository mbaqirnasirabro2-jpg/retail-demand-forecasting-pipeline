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
    out_df["error"] = np.round(out_df[target_col] - out_df["predicted_units"], 2)
    out_df["abs_error"] = np.round(np.abs(out_df["error"]), 2)

    pred_file = Path(predictions_csv)
    pred_file.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(pred_file, index=False)

    out_dir = Path(chart_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Overall Daily Actual vs Forecasted Demand
    daily_summary = (
        out_df.groupby("date", as_index=False)[[target_col, "predicted_units"]].sum()
    )
    plt.figure(figsize=(10, 4.5))
    plt.plot(daily_summary["date"], daily_summary[target_col], label="Actual Total Demand", linewidth=2)
    plt.plot(daily_summary["date"], daily_summary["predicted_units"], label="Forecasted Demand", linestyle="--", linewidth=2)
    plt.title("Test Period: Actual vs. Forecasted Daily Retail Demand (All SKUs)")
    plt.xlabel("Date")
    plt.ylabel("Units Sold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(chart_path), dpi=150)
    plt.close()

    # 2. Baseline (lag_1) vs ML Model MAE Comparison
    base_mae = mean_absolute_error(out_df[target_col], out_df["lag_1"])
    model_mae = mean_absolute_error(out_df[target_col], out_df["predicted_units"])
    plt.figure(figsize=(7, 4.2))
    bars = plt.bar(["Baseline (lag_1)", "ML Pipeline"], [base_mae, model_mae], width=0.45)
    plt.title("Test MAE Comparison: Baseline vs. ML Pipeline")
    plt.ylabel("Mean Absolute Error (Units)")
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, h + 0.2, f"{h:.2f}", ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_dir / "baseline_vs_model_mae.png", dpi=150)
    plt.close()

    # 3. SKU-Wise Actual vs Forecasted Mean Demand
    sku_summary = (
        out_df.groupby("sku", as_index=False)[[target_col, "predicted_units"]].mean()
    )
    x = np.arange(len(sku_summary["sku"]))
    width = 0.36
    plt.figure(figsize=(9, 4.5))
    plt.bar(x - width / 2, sku_summary[target_col], width, label="Actual Mean")
    plt.bar(x + width / 2, sku_summary["predicted_units"], width, label="Forecast Mean")
    plt.xticks(x, sku_summary["sku"])
    plt.title("Average Daily Demand by SKU: Actual vs. Forecast")
    plt.xlabel("SKU")
    plt.ylabel("Average Units Sold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "sku_demand_breakdown.png", dpi=150)
    plt.close()

    # 4. Forecast Error (Residual) Distribution
    plt.figure(figsize=(8, 4.2))
    plt.hist(out_df["error"], bins=20, edgecolor="black", alpha=0.8)
    plt.axvline(0, linestyle="--", linewidth=1.5)
    plt.title("Forecast Error Distribution (Actual - Predicted)")
    plt.xlabel("Prediction Error (Units)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(out_dir / "error_distribution.png", dpi=150)
    plt.close()