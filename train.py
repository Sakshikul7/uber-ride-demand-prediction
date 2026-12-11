import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


FEATURE_COLUMNS = [
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "zone_lat",
    "zone_lon",
]


def regression_metrics(actual, predicted) -> dict:
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))

    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": rmse,
        "r2": float(r2_score(actual, predicted)),
    }


def train_and_evaluate(
    hourly_data: pd.DataFrame,
    model_dir: Path,
    output_dir: Path,
) -> None:
    data = hourly_data.sort_values("pickup_hour").copy()

    # Use the earliest 80% of time observations for training and the latest
    # 20% for testing. This avoids training on observations from the future.
    split_position = int(len(data) * 0.80)

    if split_position < 10 or len(data) - split_position < 2:
        raise ValueError(
            "Not enough aggregated observations for a chronological "
            "train/test split. Check the input data."
        )

    train_data = data.iloc[:split_position].copy()
    test_data = data.iloc[split_position:].copy()

    X_train = train_data[FEATURE_COLUMNS]
    y_train = train_data["ride_count"]
    X_test = test_data[FEATURE_COLUMNS]
    y_test = test_data["ride_count"]

    # Baseline: predict the median ride count from the training period.
    baseline = DummyRegressor(strategy="median")
    baseline.fit(X_train, y_train)
    baseline_predictions = baseline.predict(X_test)

    # A non-linear model that can learn interactions between time and place.
    model = HistGradientBoostingRegressor(
        learning_rate=0.08,
        max_iter=150,
        max_leaf_nodes=20,
        l2_regularization=1.0,
        random_state=42,
    )
    model.fit(X_train, y_train)
    predictions = np.maximum(model.predict(X_test), 0)

    baseline_scores = regression_metrics(y_test, baseline_predictions)
    model_scores = regression_metrics(y_test, predictions)

    metrics = {
        "target": "ride_count",
        "features": FEATURE_COLUMNS,
        "split_method": "chronological 80/20 split",
        "training_rows": int(len(train_data)),
        "testing_rows": int(len(test_data)),
        "baseline": baseline_scores,
        "hist_gradient_boosting": model_scores,
        "note": (
            "Regression metrics are not classification accuracy. "
            "Results depend on the dataset and this feature setup."
        ),
    }

    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": model,
            "feature_columns": FEATURE_COLUMNS,
        },
        model_dir / "demand_model.joblib",
    )

    with open(output_dir / "model_metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    predictions_output = test_data[
        ["pickup_hour", "zone_lat", "zone_lon", "ride_count"]
    ].copy()
    predictions_output["predicted_ride_count"] = predictions
    predictions_output.to_csv(
        output_dir / "test_predictions.csv",
        index=False,
    )

    print("\nModel evaluation")
    print("----------------")
    print("Baseline:", baseline_scores)
    print("Gradient boosting:", model_scores)
    print(f"Metrics saved to {output_dir / 'model_metrics.json'}")
