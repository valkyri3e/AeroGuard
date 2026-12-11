
from pathlib import Path

import pandas as pd
import joblib


DATA_FOLDER = Path("data/processed_datasets")
MODEL_FOLDER = Path("models/datasets")

DATASETS = ["FD001", "FD002", "FD003", "FD004"]


def classify_risk(rul):
    if rul > 30:
        return "Normal"
    elif rul > 15:
        return "Warning"
    return "Critical"


def generate_alert(risk):
    if risk == "Critical":
        return "Immediate maintenance inspection required"
    elif risk == "Warning":
        return "Schedule maintenance inspection"
    return "No immediate maintenance required"


def calculate_health_score(rul, anomaly_status):
    score = 100

    if rul <= 15:
        score -= 60
    elif rul <= 30:
        score -= 35
    elif rul <= 50:
        score -= 15

    if anomaly_status == "Anomaly":
        score -= 25

    return max(0, score)


def classify_health(score):
    if score >= 80:
        return "Healthy"
    elif score >= 60:
        return "Monitor"
    elif score >= 40:
        return "Warning"
    return "Critical"


def maintenance_recommendation(risk, rul, health, anomaly):
    if risk == "Critical" or rul <= 15:
        return "Urgent inspection recommended"

    elif risk == "Warning" or anomaly == "Anomaly":
        return "Schedule maintenance inspection"

    elif health == "Monitor" or rul <= 50:
        return "Plan preventive maintenance"

    return "Continue routine monitoring"


for dataset_name in DATASETS:

    print(f"\n{'=' * 55}")
    print(f"Generating engine results for {dataset_name}")
    print(f"{'=' * 55}")

    data_path = DATA_FOLDER / f"{dataset_name}_processed.csv"
    dataset_model_folder = MODEL_FOLDER / dataset_name

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    # Load processed dataset.
    df = pd.read_csv(data_path)
    df = df.sort_values(
        ["engine", "cycle"]
    ).reset_index(drop=True)

    # Load RUL model and feature names.
    rul_model = joblib.load(
        dataset_model_folder / "rul_model.pkl"
    )

    rul_features = joblib.load(
        dataset_model_folder / "rul_features.pkl"
    )

    # Recreate the same features used during RUL training.
    sensor_features = [
        "HPC outlet Static pressure (psia)",
        "LPT outlet temperature (°R)",
        "Ratio of fuel flow to Ps30 (pps/psia)",
        "HPC outlet pressure (psia)",
        "Bypass Ratio"
    ]

    for col in sensor_features:
        df[f"{col}_rolling_mean_5"] = (
            df.groupby("engine")[col]
            .transform(
                lambda x: x.rolling(
                    window=5,
                    min_periods=1
                ).mean()
            )
        )

    for col in sensor_features:
        df[f"{col}_change"] = (
            df.groupby("engine")[col]
            .diff()
            .fillna(0)
        )

    # Predict RUL using the exact training feature order.
    X = df[rul_features]
    df["Predicted_RUL"] = rul_model.predict(X)
    df["Predicted_RUL"] = df["Predicted_RUL"].clip(lower=0)

    # Task 1: Engine risk detection.
    df["Risk_Level"] = df["Predicted_RUL"].apply(classify_risk)
    df["Maintenance_Alert"] = df["Risk_Level"].apply(generate_alert)

    # Load anomaly model and scaler.
    anomaly_model = joblib.load(
        dataset_model_folder / "anomaly_model.pkl"
    )

    anomaly_scaler = joblib.load(
        dataset_model_folder / "anomaly_scaler.pkl"
    )

    anomaly_features = joblib.load(
        dataset_model_folder / "anomaly_features.pkl"
    )

    X_anomaly = df[anomaly_features]
    X_scaled = anomaly_scaler.transform(X_anomaly)

    anomaly_predictions = anomaly_model.predict(X_scaled)

    df["Anomaly_Status"] = pd.Series(
        anomaly_predictions
    ).map({
        1: "Normal",
        -1: "Anomaly"
    }).values

    # Task 4: Engine health score.
    df["Health_Score"] = df.apply(
        lambda row: calculate_health_score(
            row["Predicted_RUL"],
            row["Anomaly_Status"]
        ),
        axis=1
    )

    df["Health_Status"] = df["Health_Score"].apply(
        classify_health
    )

    # Task 5: Simulated real-time monitoring results.
    monitoring_df = df[
        [
            "engine",
            "cycle",
            "Predicted_RUL",
            "Risk_Level",
            "Health_Score",
            "Health_Status",
            "Anomaly_Status",
            "Maintenance_Alert"
        ]
    ].copy()

    monitoring_df = monitoring_df.sort_values(
        ["engine", "cycle"]
    )

    # Task 6: Predictive maintenance recommendations.
    df["Maintenance_Recommendation"] = df.apply(
        lambda row: maintenance_recommendation(
            row["Risk_Level"],
            row["Predicted_RUL"],
            row["Health_Status"],
            row["Anomaly_Status"]
        ),
        axis=1
    )

    # Save all output files.
    output_folder = Path("data/results") / dataset_name
    output_folder.mkdir(parents=True, exist_ok=True)

    risk_df = df[
        [
            "engine",
            "cycle",
            "Predicted_RUL",
            "Risk_Level",
            "Maintenance_Alert"
        ]
    ]

    health_df = df[
        [
            "engine",
            "cycle",
            "Predicted_RUL",
            "Risk_Level",
            "Anomaly_Status",
            "Health_Score",
            "Health_Status"
        ]
    ]

    maintenance_df = df[
        [
            "engine",
            "cycle",
            "Predicted_RUL",
            "Risk_Level",
            "Anomaly_Status",
            "Health_Score",
            "Health_Status",
            "Maintenance_Recommendation"
        ]
    ]

    risk_df.to_csv(
        output_folder / "engine_risk_predictions.csv",
        index=False
    )

    health_df.to_csv(
        output_folder / "engine_health_results.csv",
        index=False
    )

    monitoring_df.to_csv(
        output_folder / "real_time_monitoring_results.csv",
        index=False
    )

    maintenance_df.to_csv(
        output_folder / "predictive_maintenance_results.csv",
        index=False
    )

    print("Total engine-cycle records:", len(df))
    print("Unique engines:", df["engine"].nunique())
    print("\nRisk distribution:")
    print(df["Risk_Level"].value_counts())

    print("\nHealth distribution:")
    print(df["Health_Status"].value_counts())

    print("\nAnomaly distribution:")
    print(df["Anomaly_Status"].value_counts())

    print("\nMaintenance recommendations:")
    print(df["Maintenance_Recommendation"].value_counts())

    print("\nSaved results in:", output_folder)


print("\nAll four datasets processed successfully!")
