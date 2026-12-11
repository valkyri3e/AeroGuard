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
├── app.py
├── requirements.txt
├── prepare_datasets.py
├── train_all_models.py
├── train_all_anomaly_models.py
├── generate_engine_results.py
├── compare_rul_models.py
├── data/
├── models/
└── README.md
```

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

## Project Note

AeroGuard is an educational and experimental predictive-maintenance prototype based on historical datasets and simulated monitoring. It is not intended for real-time aircraft operation or safety-critical maintenance decisions.
python -m streamlit run app.py
