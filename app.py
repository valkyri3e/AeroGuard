
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="AeroGuard | Aircraft Engine Intelligence",
    page_icon="✈️",
    layout="wide"
)

st.markdown("""
<style>
/* Dropdown selected value */
div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #172B4D !important;
}

/* Selected text */
div[data-baseweb="select"] div,
div[data-baseweb="select"] input {
    color: #172B4D !important;
    -webkit-text-fill-color: #172B4D !important;
}

/* Dropdown arrow */
div[data-baseweb="select"] svg {
    fill: #172B4D !important;
}

/* Dropdown options */
div[data-baseweb="popover"],
div[data-baseweb="popover"] [role="option"] {
    background-color: #FFFFFF !important;
    color: #172B4D !important;
}

/* Hover effect */
div[data-baseweb="popover"] [role="option"]:hover {
    background-color: #E3ECFA !important;
    color: #172B4D !important;
}
</style>
""", unsafe_allow_html=True)


# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background-color: #f3f6fb;
}

[data-testid="stSidebar"] {
    background-color: #071a38;
}

[data-testid="stSidebar"] > div {
    color: white;
}

[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
    color: white !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label,
[data-testid="stSidebar"] [role="radiogroup"] label *,
[data-testid="stSidebar"] [role="radiogroup"] p {
    color: white !important;
    -webkit-text-fill-color: white !important;
}

[data-testid="stSidebarNav"] a,
[data-testid="stSidebarNav"] span,
[data-testid="stSidebarNav"] svg {
    color: white !important;
    fill: white !important;
}

[data-testid="stSidebarNav"] a,
[data-testid="stSidebarNav"] span,
[data-testid="stSidebarNav"] svg {
    color: white !important;
    fill: white !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] *,
[data-testid="stSidebar"] [data-baseweb="select"] input {
    color: #172B4D !important;
    -webkit-text-fill-color: #172B4D !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] svg {
    fill: #172B4D !important;
}

.main-title {
    color: #102c59;
    font-size: 32px;
    font-weight: 800;
}

.info-banner {
    background: linear-gradient(110deg, #102e63, #1854ad);
    color: white;
    padding: 25px;
    border-radius: 15px;
    margin-bottom: 25px;
}

div[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e3eaf4;
}
</style>
""", unsafe_allow_html=True)


# ---------------- DATA PATHS ----------------

DATA_FOLDER = Path("data")
PROCESSED_FOLDER = DATA_FOLDER / "processed_datasets"
RESULTS_FOLDER = DATA_FOLDER / "results"

DATASETS = {
    "NASA FD001": "FD001",
    "NASA FD002": "FD002",
    "NASA FD003": "FD003",
    "NASA FD004": "FD004"
}


# ---------------- LOAD DATA ----------------

@st.cache_data
def load_dataset(dataset_code):

    processed_path = (
        PROCESSED_FOLDER /
        f"{dataset_code}_processed.csv"
    )

    result_folder = RESULTS_FOLDER / dataset_code

    health_path = result_folder / "engine_health_results.csv"
    risk_path = result_folder / "engine_risk_predictions.csv"
    maintenance_path = result_folder / "predictive_maintenance_results.csv"
    monitoring_path = result_folder / "real_time_monitoring_results.csv"

    # Support either anomaly filename.
    anomaly_candidates = [
        result_folder / "sensor_anomaly_results.csv",
        result_folder / "anomaly_results.csv",
        result_folder / "sensor anomaly results.csv"
    ]

    anomaly_path = next(
        (path for path in anomaly_candidates if path.exists()),
        None
    )

    required_files = [
        processed_path,
        health_path,
        risk_path,
        maintenance_path,
        monitoring_path
    ]

    missing_files = [
        str(path) for path in required_files
        if not path.exists()
    ]

    if anomaly_path is None:
        missing_files.append(
            str(result_folder / "sensor_anomaly_results.csv")
        )

    if missing_files:
        raise FileNotFoundError(
            "Missing required files:\n" +
            "\n".join(missing_files)
        )

    sensor_data = pd.read_csv(processed_path)
    health = pd.read_csv(health_path)
    risk = pd.read_csv(risk_path)
    anomalies = pd.read_csv(anomaly_path)
    maintenance = pd.read_csv(maintenance_path)
    monitoring = pd.read_csv(monitoring_path)

    return (
        sensor_data,
        health,
        risk,
        anomalies,
        maintenance,
        monitoring
    )


# ---------------- SIDEBAR ----------------

st.sidebar.markdown("# ✈️ AeroGuard")
st.sidebar.caption("Aircraft Engine Intelligence")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "🏠 Dashboard",
        "📈 Engine Monitoring",
        "📊 Sensor Data",
        "🔧 Maintenance"
    ]
)

st.sidebar.divider()
st.sidebar.markdown("### Engine Selection")

selected_dataset = st.sidebar.selectbox(
    "Select NASA Dataset",
    list(DATASETS.keys())
)

dataset_code = DATASETS[selected_dataset]

try:
    (
        sensor_df,
        health_df,
        risk_df,
        anomaly_df,
        maintenance_df,
        monitoring_df
    ) = load_dataset(dataset_code)

except Exception as error:
    st.error(f"Unable to load project data: {error}")
    st.stop()


# ---------------- ENGINE SELECTION ----------------

engine_ids = sorted(health_df["engine"].unique())

selected_engine = st.sidebar.selectbox(
    "Engine Number",
    engine_ids
)

st.sidebar.divider()
st.sidebar.markdown("### System Status")
st.sidebar.success("Historical Dataset Loaded")

st.sidebar.caption(
    f"Data source: NASA {dataset_code}"
)


# ---------------- SENSOR COLUMNS ----------------

possible_sensor_columns = [
    "Fan inlet temperature (°R)",
    "LPC outlet temperature (°R)",
    "HPC outlet temperature (°R)",
    "LPT outlet temperature (°R)",
    "Fan inlet Pressure (psia)",
    "bypass-duct pressure (psia)",
    "HPC outlet pressure (psia)",
    "Physical fan speed (rpm)",
    "Physical core speed (rpm)",
    "Engine pressure ratio (P50/P2)",
    "HPC outlet Static pressure (psia)",
    "Ratio of fuel flow to Ps30 (pps/psia)",
    "Corrected fan speed (rpm)",
    "Corrected core speed (rpm)",
    "Bypass Ratio",
    "Bleed Enthalpy",
    "High-pressure turbines Cool air flow",
    "Low-pressure turbines Cool air flow"
]

sensor_columns = [
    col for col in possible_sensor_columns
    if col in sensor_df.columns
]


# ---------------- FILTER DATA ----------------

engine_health = health_df[
    health_df["engine"] == selected_engine
].sort_values("cycle")

engine_risk = risk_df[
    risk_df["engine"] == selected_engine
].sort_values("cycle")

engine_anomaly = anomaly_df[
    anomaly_df["engine"] == selected_engine
].sort_values("cycle")

engine_maintenance = maintenance_df[
    maintenance_df["engine"] == selected_engine
].sort_values("cycle")

engine_monitoring = monitoring_df[
    monitoring_df["engine"] == selected_engine
].sort_values("cycle")

engine_sensors = sensor_df[
    sensor_df["engine"] == selected_engine
].sort_values("cycle")

latest = engine_health.iloc[-1]


# ---------------- COMMON HEADER ----------------

st.markdown(
    '<div class="main-title">AeroGuard</div>',
    unsafe_allow_html=True
)

st.caption(
    "Aircraft Engine Health Monitoring & Predictive Maintenance"
)

st.caption(f"Selected dataset: {selected_dataset}")


# ==================================================
# PAGE 1: DASHBOARD
# ==================================================

if page == "🏠 Dashboard":

    st.markdown("""
    <div class="info-banner">
        <h2>Engine Intelligence Dashboard</h2>
        <p>Monitor engine health, identify potential risks
        and explore predictive maintenance results.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Overall Dataset Overview")

    total_engines = health_df["engine"].nunique()
    total_readings = len(anomaly_df)

    total_anomalies = (
        anomaly_df["Anomaly_Status"] == "Anomaly"
    ).sum()

    average_health = health_df["Health_Score"].mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Engines", total_engines)
    col2.metric("Sensor Readings", f"{total_readings:,}")
    col3.metric("Anomalies Detected", f"{total_anomalies:,}")
    col4.metric("Average Health Score", f"{average_health:.1f}")

    st.divider()

    st.markdown("### Overall Engine Risk Distribution")

    overall_risk = (
        risk_df["Risk_Level"]
        .value_counts()
        .reset_index()
    )

    overall_risk.columns = ["Risk Level", "Count"]

    fig = px.pie(
        overall_risk,
        names="Risk Level",
        values="Count",
        hole=0.45,
        title=f"Risk Distribution Across {dataset_code}"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Engine Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Selected Engine",
        f"Engine {selected_engine}"
    )

    col2.metric(
        "Recorded Cycles",
        len(engine_health)
    )

    col3.metric(
        "Latest Predicted RUL",
        f"{latest['Predicted_RUL']:.1f}"
    )

    col4.metric(
        "Latest Health Score",
        f"{latest['Health_Score']:.1f}"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.markdown("### Engine Health Trend")

        fig = px.line(
            engine_health,
            x="cycle",
            y="Health_Score",
            title="Health Score Across Cycles",
            markers=True
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.markdown("### Risk Distribution")

        risk_counts = (
            engine_risk["Risk_Level"]
            .value_counts()
            .reset_index()
        )

        risk_counts.columns = ["Risk Level", "Count"]

        fig = px.pie(
            risk_counts,
            names="Risk Level",
            values="Count",
            hole=0.4,
            title="Selected Engine Risk Levels"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Latest Engine Information")

    st.dataframe(
        engine_health[
            [
                "engine",
                "cycle",
                "Predicted_RUL",
                "Risk_Level",
                "Health_Score",
                "Health_Status"
            ]
        ].tail(10),
        use_container_width=True
    )

    # RUL Model Comparison
    st.divider()

    st.markdown("### RUL Model Performance Comparison")

    comparison_path = RESULTS_FOLDER / "rul_model_comparison.csv"

    if comparison_path.exists():

        comparison_df = pd.read_csv(comparison_path)

        dataset_comparison = comparison_df[
            comparison_df["Dataset"] == dataset_code
        ].copy()

        if not dataset_comparison.empty:

            st.caption(
                f"Baseline vs Improved Model – {dataset_code}"
            )

            st.dataframe(
                dataset_comparison.round(4),
                use_container_width=True,
                hide_index=True
            )

            fig = px.bar(
                dataset_comparison,
                x="Model",
                y=["MAE", "RMSE"],
                barmode="group",
                title="Baseline vs Improved Model Error"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.info("No comparison results available for this dataset.")

    else:
        st.warning("RUL model comparison file not found.")


# ==================================================
# PAGE 2: ENGINE MONITORING
# ==================================================

elif page == "📈 Engine Monitoring":

    st.markdown("## Engine Monitoring")

    st.caption(
        f"Sensor trends for Engine {selected_engine} | {dataset_code}"
    )

    selected_sensor = st.selectbox(
        "Choose a sensor to inspect",
        sensor_columns
    )

    sensor_data = engine_sensors[
        ["engine", "cycle", selected_sensor]
    ].dropna()

    current_value = sensor_data[selected_sensor].iloc[-1]
    mean_value = sensor_data[selected_sensor].mean()
    min_value = sensor_data[selected_sensor].min()
    max_value = sensor_data[selected_sensor].max()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Current", f"{current_value:.2f}")
    c2.metric("Mean", f"{mean_value:.2f}")
    c3.metric("Minimum", f"{min_value:.2f}")
    c4.metric("Maximum", f"{max_value:.2f}")

    st.markdown("### Full Sensor Trend")

    fig = px.line(
        sensor_data,
        x="cycle",
        y=selected_sensor,
        markers=True,
        title=f"{selected_sensor} – Engine {selected_engine}",
        labels={
            "cycle": "Operating Cycle",
            selected_sensor: "Sensor Reading"
        }
    )

    fig.update_layout(
        template="plotly_white",
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Engine Condition")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Health Status",
        str(latest["Health_Status"])
    )

    c2.metric(
        "Risk Level",
        str(latest["Risk_Level"])
    )

    c3.metric(
        "Predicted RUL",
        f"{latest['Predicted_RUL']:.2f}"
    )

    st.markdown("### Monitoring Results")

    st.dataframe(
        engine_monitoring.tail(10),
        use_container_width=True
    )


# ==================================================
# PAGE 3: SENSOR DATA
# ==================================================

elif page == "📊 Sensor Data":

    st.markdown("## Sensor Data Analysis")

    st.caption(
        f"Recorded sensor readings for Engine {selected_engine}"
    )

    selected_sensors = st.multiselect(
        "Select sensors to compare",
        sensor_columns,
        default=sensor_columns[:3]
    )

    if selected_sensors:

        chart_data = engine_sensors[
            ["cycle"] + selected_sensors
        ]

        fig = px.line(
            chart_data,
            x="cycle",
            y=selected_sensors,
            title="Sensor Readings Across Operating Cycles"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Sensor Readings Table")

    st.dataframe(
        engine_sensors[
            ["cycle"] + sensor_columns
        ],
        use_container_width=True
    )

    st.markdown("### Anomaly Detection Results")

    anomaly_summary = (
        engine_anomaly["Anomaly_Status"]
        .value_counts()
        .reset_index()
    )

    anomaly_summary.columns = ["Status", "Count"]

    fig = px.bar(
        anomaly_summary,
        x="Status",
        y="Count",
        text="Count",
        title="Normal vs Anomalous Readings"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        engine_anomaly,
        use_container_width=True
    )


# ==================================================
# PAGE 4: MAINTENANCE
# ==================================================

elif page == "🔧 Maintenance":

    st.markdown("## Predictive Maintenance")

    st.caption(
        f"Maintenance analysis for Engine {selected_engine}"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Predicted RUL",
        f"{latest['Predicted_RUL']:.2f}"
    )

    c2.metric(
        "Risk Level",
        str(latest["Risk_Level"])
    )

    c3.metric(
        "Health Status",
        str(latest["Health_Status"])
    )

    st.divider()

    st.markdown("### Latest Maintenance Recommendation")

    latest_maintenance = engine_maintenance.iloc[-1]

    st.info(
        str(latest_maintenance["Maintenance_Recommendation"])
    )

    st.markdown("### Maintenance History")

    st.dataframe(
        engine_maintenance[
            [
                "engine",
                "cycle",
                "Predicted_RUL",
                "Risk_Level",
                "Health_Status",
                "Maintenance_Recommendation"
            ]
        ],
        use_container_width=True
    )

    # Download Engine Analysis Report.
    report_df = engine_health.merge(
        engine_anomaly[
            ["engine", "cycle", "Anomaly_Status"]
        ],
        on=["engine", "cycle"],
        how="left"
    )

    report_df = report_df.merge(
        engine_maintenance[
            ["engine", "cycle", "Maintenance_Recommendation"]
        ],
        on=["engine", "cycle"],
        how="left"
    )

    csv_report = report_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download Engine Report",
        data=csv_report,
        file_name=(
            f"AeroGuard_{dataset_code}_"
            f"Engine_{selected_engine}_Report.csv"
        ),
        mime="text/csv"
    )


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    f"AeroGuard | Machine Learning Based Aircraft Engine "
    f"Monitoring Prototype | {dataset_code}"
)

st.caption(
    "Historical dataset analysis with simulated cycle monitoring. "
    "Not intended for live aircraft monitoring or operational "
    "maintenance decisions."
)
