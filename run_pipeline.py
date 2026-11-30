import yaml

from src.data_generator import generate_retail_data, save_retail_data
from src.evaluate import compute_metrics, save_predictions_and_chart
from src.features import add_time_series_features
from src.pipeline import (
    build_forecast_pipeline,
    chronological_split,
    evaluate_time_series_cv,
)


def main() -> None:
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_df = generate_retail_data(
        n_days=cfg["data"]["n_days"],
        seed=cfg["data"]["seed"],
    )
    save_retail_data(raw_df, cfg["data"]["output_csv"])

    feat_df = add_time_series_features(
        df=raw_df,
        sku_col=cfg["features"]["sku_col"],
        date_col=cfg["features"]["date_col"],
        target_col=cfg["features"]["target_col"],
        lags=cfg["features"]["lags"],
        rolling_windows=cfg["features"]["rolling_windows"],
    )

    num_cols = cfg["features"]["num_cols"]
    cat_cols = cfg["features"]["cat_cols"]
    feature_cols = num_cols + cat_cols
    target_col = cfg["features"]["target_col"]

    _, test_df, X_train, y_train, X_test, y_test = chronological_split(
        df=feat_df,
        feature_cols=feature_cols,
        target_col=target_col,
        date_col=cfg["features"]["date_col"],
        test_days=cfg["model"]["test_days"],
    )

    pipeline = build_forecast_pipeline(
        num_cols=num_cols,
        cat_cols=cat_cols,
        max_iter=cfg["model"]["max_iter"],
        random_state=cfg["model"]["random_state"],
    )

    cv_mae = evaluate_time_series_cv(
        pipeline=pipeline,
        X_train=X_train,
        y_train=y_train,
        n_splits=cfg["model"]["n_splits"],
    )

    pipeline.fit(X_train, y_train)
    test_preds = pipeline.predict(X_test)

    baseline_metrics = compute_metrics(y_test, test_df["lag_1"])
    model_metrics = compute_metrics(y_test, test_preds)

    save_predictions_and_chart(
        test_df=test_df,
        preds=test_preds,
        target_col=target_col,
        predictions_csv=cfg["outputs"]["predictions_csv"],
        chart_path=cfg["outputs"]["chart_path"],
    )

    print(f"CV Mean MAE (Train):      {cv_mae:.2f}")
    print(f"Baseline (lag_1) Test:    {baseline_metrics}")
    print(f"Pipeline Model Test:      {model_metrics}")


if __name__ == "__main__":
    main()