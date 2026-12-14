# AeroGuard ✈️

**Aircraft Engine Predictive Maintenance and Health Monitoring System Using Machine Learning**

AeroGuard is a machine-learning-based project that analyzes NASA turbofan engine datasets to estimate engine failure risk, detect sensor anomalies, predict Remaining Useful Life (RUL), and support predictive maintenance.

## Features

- **Engine Failure Risk Detection** – Identifies potential engine failure risk.
- **Sensor Anomaly Detection** – Detects unusual patterns in sensor readings.
- **Remaining Useful Life (RUL) Prediction** – Estimates the remaining useful life of an engine.
- **Engine Health Score** – Provides an indication of engine health.
- **Simulated Engine Monitoring** – Displays simulated engine monitoring results.
- **Predictive Maintenance** – Supports maintenance planning using model predictions.

## Datasets

The project uses NASA turbofan engine degradation datasets:

- FD001
- FD002
- FD003
- FD004

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn

## Project Structure

```text
AeroGuard/
│
├── app.py
├── requirements.txt
├── prepare_datasets.py
├── train_all_models.py
├── train_all_anomaly_models.py
├── generate_engine_results.py
├── compare_rul_models.py
│
├── data/
│   ├── datasets/
│   ├── processed_datasets/
│   ├── results/
│   ├── engine_health_results.csv
│   ├── engine_risk_predictions.csv
│   ├── predictive_maintenance_results.csv
│   ├── real_time_monitoring_results.csv
│   └── sensor_anomaly_results.csv
│
└── models/
    ├── datasets/
    ├── baseline_gradient_boosting_model.pkl
    ├── improved_gradient_boosting_model.pkl
    ├── improved_model_features.pkl
    ├── sensor_anomaly_model.pkl
    └── sensor_anomaly_scaler.pkl
```

### Key Files and Their Purpose

| File / Folder | Description |
|---|---|
| `app.py` | Main Streamlit application containing the dashboard and monitoring pages. |
| `requirements.txt` | Lists the Python libraries required to run the project. |
| `prepare_datasets.py` | Prepares the NASA turbofan datasets for model development. |
| `train_all_models.py` | Trains the Remaining Useful Life (RUL) prediction models. |
| `train_all_anomaly_models.py` | Trains the sensor anomaly detection models. |
| `generate_engine_results.py` | Generates engine health, risk, and monitoring results. |
| `compare_rul_models.py` | Compares the performance of RUL prediction models. |
| `data/` | Stores datasets, processed data, and generated results. |
| `models/` | Stores trained machine-learning models and supporting files. |

### Important Model Files

- `baseline_gradient_boosting_model.pkl` – Baseline RUL prediction model.
- `improved_gradient_boosting_model.pkl` – Improved RUL prediction model.
- `improved_model_features.pkl` – Stores the features required by the improved model.
- `sensor_anomaly_model.pkl` – Trained sensor anomaly detection model.
- `sensor_anomaly_scaler.pkl` – Stores the scaler used for sensor data preprocessing.

## How to Run the Application

1. Clone or download this repository.
2. Open the project folder in a terminal.
3. Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

4. Start the Streamlit application:

```bash
python -m streamlit run app.py
```

