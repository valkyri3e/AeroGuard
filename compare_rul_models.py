
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_DIR = Path("data/processed_datasets")
OUTPUT_DIR = Path("data/results")

DATASETS = ["FD001", "FD002", "FD003", "FD004"]

SENSOR_FEATURES = [
    "HPC outlet Static pressure (psia)",
    "LPT outlet temperature (°R)",
    "Ratio of fuel flow to Ps30 (pps/psia)",
    "HPC outlet pressure (psia)",
    "Bypass Ratio"
]

results = []

for dataset in DATASETS:
    print(f"\nProcessing {dataset}...")

    df = pd.read_csv(DATA_DIR / f"{dataset}_processed.csv")
    df = df.sort_values(["engine", "cycle"]).copy()

    # Original features for the baseline model
    y = df["RUL"].copy()
    groups = df["engine"].copy()
    X_baseline = df.drop(columns=["engine", "RUL"]).copy()

    # Create additional features for the improved model
    for sensor in SENSOR_FEATURES:
        df[f"{sensor}_rolling_mean_5"] = (
            df.groupby("engine")[sensor]
            .transform(lambda x: x.rolling(5, min_periods=1).mean())
        )

        df[f"{sensor}_diff"] = (
            df.groupby("engine")[sensor]
            .diff()
            .fillna(0)
        )

    X_improved = df.drop(columns=["engine", "RUL"]).copy()

    # Same train/test split for both models
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X_baseline, y, groups)
    )

    # Train baseline model
    baseline_model = GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    )

    baseline_model.fit(
        X_baseline.iloc[train_idx],
        y.iloc[train_idx]
    )

    baseline_predictions = baseline_model.predict(
        X_baseline.iloc[test_idx]
    )

    # Train improved model
    improved_model = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )

    improved_model.fit(
        X_improved.iloc[train_idx],
        y.iloc[train_idx]
    )

    improved_predictions = improved_model.predict(
        X_improved.iloc[test_idx]
    )

    # Evaluate both models
    for model_name, predictions in [
        ("Baseline", baseline_predictions),
        ("Improved", improved_predictions)
    ]:
        results.append({
            "Dataset": dataset,
            "Model": model_name,
            "MAE": mean_absolute_error(y.iloc[test_idx], predictions),
            "RMSE": np.sqrt(
                mean_squared_error(y.iloc[test_idx], predictions)
            ),
            "R2 Score": r2_score(y.iloc[test_idx], predictions)
        })

    print(f"{dataset} comparison completed.")

# Save comparison results
results_df = pd.DataFrame(results)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_path = OUTPUT_DIR / "rul_model_comparison.csv"
results_df.to_csv(output_path, index=False)

print("\n========== RUL MODEL COMPARISON ==========")
print(results_df.to_string(index=False))
print(f"\nResults saved to: {output_path}")
