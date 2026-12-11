
from pathlib import Path

import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest


DATA_FOLDER = Path("data/processed_datasets")
MODEL_FOLDER = Path("models/datasets")

DATASETS = ["FD001", "FD002", "FD003", "FD004"]

ANOMALY_SENSORS = [
    "LPC outlet temperature (°R)",
    "HPC outlet temperature (°R)",
    "LPT outlet temperature (°R)",
    "HPC outlet pressure (psia)",
    "HPC outlet Static pressure (psia)",
    "Physical fan speed (rpm)",
    "Physical core speed (rpm)",
    "Ratio of fuel flow to Ps30 (pps/psia)",
    "Bypass Ratio",
    "Bleed Enthalpy"
]


for dataset_name in DATASETS:

    print(f"\n{'=' * 50}")
    print(f"Training anomaly model for {dataset_name}")
    print(f"{'=' * 50}")

    file_path = DATA_FOLDER / f"{dataset_name}_processed.csv"

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path)

    # Verify that all original sensor features are available.
    missing = [
        col for col in ANOMALY_SENSORS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset_name} is missing sensor columns: {missing}"
        )

    # Select the original ten sensor features.
    X = df[ANOMALY_SENSORS].copy()

    # Standardize sensor readings.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train the anomaly detection model.
    anomaly_model = IsolationForest(
        contamination=0.05,
        random_state=42
    )

    predictions = anomaly_model.fit_predict(X_scaled)

    # Convert predictions into readable labels.
    anomaly_status = pd.Series(predictions).map({
        1: "Normal",
        -1: "Anomaly"
    })

    normal_count = int((anomaly_status == "Normal").sum())
    anomaly_count = int((anomaly_status == "Anomaly").sum())

    # Save model, scaler, and feature names.
    output_folder = MODEL_FOLDER / dataset_name
    output_folder.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        anomaly_model,
        output_folder / "anomaly_model.pkl"
    )

    joblib.dump(
        scaler,
        output_folder / "anomaly_scaler.pkl"
    )

    joblib.dump(
        ANOMALY_SENSORS,
        output_folder / "anomaly_features.pkl"
    )

    # Save anomaly results with engine and cycle information.
    results = df[["engine", "cycle"]].copy()
    results["Anomaly_Status"] = anomaly_status.values

    results.to_csv(
        output_folder / "anomaly_results.csv",
        index=False
    )

    print("Training completed!")
    print("Sensor features used:", len(ANOMALY_SENSORS))
    print("Normal readings:", normal_count)
    print("Anomalies detected:", anomaly_count)
    print("Saved model in:", output_folder)


print("\nAll four anomaly detection models trained successfully!")
