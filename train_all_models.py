
import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib


DATA_FOLDER = Path("data/processed_datasets")
MODEL_FOLDER = Path("models/datasets")

SENSOR_FEATURES = [
    "HPC outlet Static pressure (psia)",
    "LPT outlet temperature (°R)",
    "Ratio of fuel flow to Ps30 (pps/psia)",
    "HPC outlet pressure (psia)",
    "Bypass Ratio"
]

DATASETS = ["FD001", "FD002", "FD003", "FD004"]


for dataset_name in DATASETS:

    print(f"\n{'=' * 50}")
    print(f"Training RUL model for {dataset_name}")
    print(f"{'=' * 50}")

    file_path = DATA_FOLDER / f"{dataset_name}_processed.csv"

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path)

    df = df.sort_values(
        by=["engine", "cycle"]
    ).reset_index(drop=True)

    # Check that the five original sensor features exist.
    missing = [
        col for col in SENSOR_FEATURES
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset_name} is missing these sensor columns: {missing}"
        )

    # Create rolling-average features.
    for col in SENSOR_FEATURES:
        df[f"{col}_rolling_mean_5"] = (
            df.groupby("engine")[col]
            .transform(
                lambda x: x.rolling(
                    window=5,
                    min_periods=1
                ).mean()
            )
        )

    # Create sensor-change features.
    for col in SENSOR_FEATURES:
        df[f"{col}_change"] = (
            df.groupby("engine")[col]
            .diff()
            .fillna(0)
        )

    # Prepare model inputs and target.
    X = df.drop(columns=["engine", "RUL"])
    y = df["RUL"]

    # Split by engine to avoid putting the same engine
    # in both training and testing data.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=df["engine"])
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    # Use the same improved model settings as the notebook.
    model = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    # Evaluate model performance.
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    # Save model and its feature names.
    output_folder = MODEL_FOLDER / dataset_name
    output_folder.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        model,
        output_folder / "rul_model.pkl"
    )

    joblib.dump(
        list(X.columns),
        output_folder / "rul_features.pkl"
    )

    metrics = {
        "dataset": dataset_name,
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
        "training_engines": int(df.iloc[train_idx]["engine"].nunique()),
        "testing_engines": int(df.iloc[test_idx]["engine"].nunique()),
        "training_rows": len(train_idx),
        "testing_rows": len(test_idx)
    }

    with open(
        output_folder / "rul_metrics.json",
        "w"
    ) as f:
        json.dump(metrics, f, indent=4)

    print("Training completed!")
    print("Features:", len(X.columns))
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))
    print("Saved model in:", output_folder)


print("\nAll four RUL models trained successfully!")
