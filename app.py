
import os
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px

# ==============================================
# SMART BMS DASHBOARD
# ==============================================

st.set_page_config(
    page_title="Smart BMS Dashboard",
    page_icon="🔋",
    layout="wide"
)


# ==============================================
# LOAD DATA
# ==============================================

root_folder = os.path.dirname(os.path.abspath(__file__))

normal_file = os.path.join(
    root_folder,
    "SmartBMS_Normal_Dataset.csv"
)

fault_file = os.path.join(
    root_folder,
    "SmartBMS_Fault_Dataset.csv"
)

data = pd.read_csv(normal_file)
fault_data = pd.read_csv(fault_file)
latest = data.iloc[-1]

fault_model = joblib.load(
    os.path.join(
        root_folder,
        "SmartBMS_RandomForest_Model.joblib"
    )
)

feature_columns = joblib.load(
    os.path.join(
        root_folder,
        "SmartBMS_Feature_Columns.joblib"
    )
)

# ==============================================
# LOAD BALANCING RESULTS AND PREDICTIVE MODEL
# ==============================================

balancing_folder = root_folder
predictive_model_folder = root_folder

threshold_data = pd.read_csv(
    os.path.join(
        balancing_folder,
        "Threshold_Balancing_Results.csv"
    )
)

predictive_data = pd.read_csv(
    os.path.join(
        balancing_folder,
        "Predictive_Balancing_Results.csv"
    )
)

balancing_comparison = pd.read_csv(
    os.path.join(
        balancing_folder,
        "Balancing_Performance_Comparison.csv"
    )
)

predictive_model = joblib.load(
    os.path.join(
        predictive_model_folder,
        "SmartBMS_Predictive_RF_Model.joblib"
    )
)

predictive_features = joblib.load(
    os.path.join(
        predictive_model_folder,
        "SmartBMS_Predictive_Features.joblib"
    )
)

predictive_metrics = pd.read_csv(
    os.path.join(
        predictive_model_folder,
        "Predictive_Model_Performance.csv"
    )
)


# ==============================================
# LOAD BALANCING RESULTS AND PREDICTIVE MODEL
# ==============================================

balancing_folder = os.path.join(
    root_folder,
    "Balancing_Results"
)

predictive_model_folder = os.path.join(
    balancing_folder,
    "Predictive_Models"
)

threshold_data = pd.read_csv(
    os.path.join(
        balancing_folder,
        "Threshold_Balancing_Results.csv"
    )
)

predictive_data = pd.read_csv(
    os.path.join(
        balancing_folder,
        "Predictive_Balancing_Results.csv"
    )
)

balancing_comparison = pd.read_csv(
    os.path.join(
        balancing_folder,
        "Balancing_Performance_Comparison.csv"
    )
)

predictive_model = joblib.load(
    os.path.join(
        predictive_model_folder,
        "SmartBMS_Predictive_RF_Model.joblib"
    )
)

predictive_features = joblib.load(
    os.path.join(
        predictive_model_folder,
        "SmartBMS_Predictive_Features.joblib"
    )
)

predictive_metrics = pd.read_csv(
    os.path.join(
        predictive_model_folder,
        "Predictive_Model_Performance.csv"
    )
)

# ==============================================
# SIDEBAR NAVIGATION
# ==============================================

st.sidebar.title("🔋 Smart BMS")
st.sidebar.write("Battery Management System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Cell Monitoring",
        "Fault Detection",
        "Predictive Balancing",
        "Safety & Protection",
        "Reports"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Smart BMS | MLDL Project")

# ==============================================
# PAGE 1 - OVERVIEW
# ==============================================

if page == "Overview":

    st.title("🔋 Smart Battery Management System")

    st.write(
        "Real-time monitoring and intelligent battery "
        "protection using machine learning and simulation."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Pack Voltage",
        f"{latest['Pack_Voltage']:.2f} V"
    )

    col2.metric(
        "SOC Difference",
        f"{latest['SOC_Difference'] * 100:.2f}%"
    )

    col3.metric(
        "Maximum Temperature",
        f"{latest['Maximum_Temperature']:.2f} °C"
    )

    col4.metric(
        "Voltage Difference",
        f"{latest['Voltage_Difference']:.3f} V"
    )

    st.subheader("Battery Cell SOC")

    soc_values = pd.DataFrame({
        "Cell": [
            "Cell 1",
            "Cell 2",
            "Cell 3",
            "Cell 4"
        ],
        "SOC": [
            latest["Cell_1_SOC"] * 100,
            latest["Cell_2_SOC"] * 100,
            latest["Cell_3_SOC"] * 100,
            latest["Cell_4_SOC"] * 100
        ]
    })

    fig = px.bar(
        soc_values,
        x="Cell",
        y="SOC",
        color="Cell",
        title="State of Charge of Four Cells"
    )

    fig.update_layout(
        yaxis_title="SOC (%)",
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Battery Pack Voltage")

    fig = px.line(
        data,
        x="Observation_Index",
        y="Pack_Voltage",
        title="Pack Voltage During Simulation"
    )

    st.plotly_chart(fig, use_container_width=True)

# ==============================================
# PAGE 2 - CELL MONITORING
# ==============================================

elif page == "Cell Monitoring":

    st.title("📊 Cell Monitoring")

    st.write(
        "Monitor the SOC, voltage and temperature "
        "of each battery cell."
    )

    selected_cell = st.selectbox(
        "Select Battery Cell",
        ["Cell 1", "Cell 2", "Cell 3", "Cell 4"]
    )

    soc_column = selected_cell.replace(" ", "_") + "_SOC"
    voltage_column = selected_cell.replace(" ", "_") + "_Voltage"
    temperature_column = selected_cell.replace(" ", "_") + "_Temperature"

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "SOC",
        f"{latest[soc_column] * 100:.2f}%"
    )

    col2.metric(
        "Voltage",
        f"{latest[voltage_column]:.2f} V"
    )

    col3.metric(
        "Temperature",
        f"{latest[temperature_column]:.2f} °C"
    )

    st.subheader(f"{selected_cell} Monitoring")

    fig = px.line(
        data,
        x="Observation_Index",
        y=[
            soc_column,
            voltage_column,
            temperature_column
        ],
        title=f"{selected_cell} Parameters During Simulation"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Latest Cell Measurements")

    cell_table = pd.DataFrame({
        "Parameter": [
            "SOC (%)",
            "Voltage (V)",
            "Temperature (°C)"
        ],
        "Value": [
            latest[soc_column] * 100,
            latest[voltage_column],
            latest[temperature_column]
        ]
    })

    st.dataframe(cell_table, use_container_width=True)

# ==============================================
# PAGE 3 - FAULT DETECTION
# ==============================================

elif page == "Fault Detection":

    st.title("🚨 Battery Fault Detection")

    st.write(
        "Random Forest based battery fault classification."
    )

    st.info(
        "The model uses simulated battery data. "
        "Its results should not be interpreted as "
        "validation on a physical battery pack."
    )

    st.subheader("Fault Dataset Distribution")

    fault_counts = fault_data["Fault_Status"].value_counts().reset_index()
    fault_counts.columns = ["Fault Type", "Count"]

    fig = px.bar(
        fault_counts,
        x="Fault Type",
        y="Count",
        color="Fault Type",
        title="Distribution of Battery Conditions"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Predict Battery Condition")

    input_values = {}

    input_values["Current"] = st.number_input(
        "Current (A)",
        value=float(latest["Current"])
    )

    for i in range(1, 5):

        input_values[f"Cell_{i}_SOC"] = st.number_input(
            f"Cell {i} SOC",
            value=float(latest[f"Cell_{i}_SOC"])
        )

    for i in range(1, 5):

        input_values[f"Cell_{i}_Voltage"] = st.number_input(
            f"Cell {i} Voltage (V)",
            value=float(latest[f"Cell_{i}_Voltage"])
        )

    for i in range(1, 5):

        input_values[f"Cell_{i}_Temperature"] = st.number_input(
            f"Cell {i} Temperature (°C)",
            value=float(latest[f"Cell_{i}_Temperature"])
        )

    input_values["Pack_Voltage"] = st.number_input(
        "Pack Voltage (V)",
        value=float(latest["Pack_Voltage"])
    )

    input_values["Voltage_Difference"] = st.number_input(
        "Voltage Difference",
        value=float(latest["Voltage_Difference"])
    )

    input_values["SOC_Difference"] = st.number_input(
        "SOC Difference",
        value=float(latest["SOC_Difference"])
    )

    input_values["Temperature_Difference"] = st.number_input(
        "Temperature Difference",
        value=float(latest["Temperature_Difference"])
    )

    input_values["Maximum_Temperature"] = st.number_input(
        "Maximum Temperature (°C)",
        value=float(latest["Maximum_Temperature"])
    )

    if st.button("Predict Battery Condition"):

        input_df = pd.DataFrame(
            [input_values]
        )

        input_df = input_df[feature_columns]

        prediction = fault_model.predict(input_df)[0]

        st.success(
            f"Predicted Battery Condition: {prediction}"
        )

# ==============================================
# PAGE 4 - PREDICTIVE BALANCING
# ==============================================

elif page == "Predictive Balancing":

    st.title("🔮 Predictive Cell Balancing")

    st.write(
        "Comparison of threshold-based and "
        "Random Forest predictive cell balancing."
    )

    st.info(
        "The predictive model forecasts SOC imbalance "
        "60 observations ahead using simulated data."
    )

    st.subheader("Predictive Model Performance")

    # Convert vertical CSV metrics into a dictionary
    metric_values = dict(
        zip(
            predictive_metrics["Metric"],
            predictive_metrics["Value"]
        )
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "MAE",
        f"{metric_values['MAE']:.6f}"
    )

    col2.metric(
        "RMSE",
        f"{metric_values['RMSE']:.6f}"
    )

    col3.metric(
        "R² Score",
        f"{metric_values['R2']:.4f}"
    )

    st.subheader("Balancing Operations")

    col1, col2 = st.columns(2)

    threshold_operations = int(
        threshold_data["Balancing_Operation"].sum()
    )

    predictive_operations = int(
        predictive_data["Predictive_Balancing_Operation"].sum()
    )

    col1.metric(
        "Threshold-Based Operations",
        threshold_operations
    )

    col2.metric(
        "Predictive Operations",
        predictive_operations
    )

    st.subheader("SOC Imbalance Comparison")

    comparison_plot = pd.DataFrame({
        "Observation": data["Observation_Index"],
        "Original": data["SOC_Difference"],
        "Threshold-Based": threshold_data["SOC_Difference_After"],
        "Predictive": predictive_data["SOC_Difference_After"]
    })

    fig = px.line(
        comparison_plot,
        x="Observation",
        y=[
            "Original",
            "Threshold-Based",
            "Predictive"
        ],
        title="SOC Imbalance During Simulation"
    )

    fig.update_layout(
        yaxis_title="SOC Difference"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Balancing Performance Comparison")

    st.dataframe(
        balancing_comparison,
        use_container_width=True
    )

# ==============================================
# PAGE 5 - SAFETY AND PROTECTION
# ==============================================

elif page == "Safety & Protection":

    st.title("🛡️ Safety and Protection")

    st.write(
        "Battery protection limits used in the "
        "Smart BMS simulation."
    )

    protection_parameters = pd.DataFrame({
        "Protection Parameter": [
            "Minimum Cell Voltage",
            "Maximum Cell Voltage",
            "Maximum Temperature",
            "Maximum Balancing Current"
        ],
        "Limit": [
            "2.5 V",
            "4.2 V",
            "45 °C",
            "1.0 A"
        ]
    })

    st.subheader("Protection Limits")

    st.dataframe(
        protection_parameters,
        use_container_width=True
    )

    st.subheader("Latest Battery Status")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Maximum Temperature",
        f"{latest['Maximum_Temperature']:.2f} °C"
    )

    col2.metric(
        "Minimum Cell Voltage",
        f"{min(latest[f'Cell_{i}_Voltage'] for i in range(1, 5)):.2f} V"
    )

    col3.metric(
        "Maximum Cell Voltage",
        f"{max(latest[f'Cell_{i}_Voltage'] for i in range(1, 5)):.2f} V"
    )

# ==============================================
# PAGE 6 - REPORTS
# ==============================================

elif page == "Reports":

    st.title("📑 Smart BMS Reports")

    st.subheader("Balancing Performance")

    st.dataframe(
        balancing_comparison,
        use_container_width=True
    )

    st.subheader("Predictive Model Performance")

    st.dataframe(
        predictive_metrics,
        use_container_width=True
    )

    st.subheader("Download Reports")

    csv_predictive = predictive_data.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Predictive Balancing Results",
        data=csv_predictive,
        file_name="Predictive_Balancing_Results.csv",
        mime="text/csv"
    )

    csv_comparison = balancing_comparison.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Balancing Comparison",
        data=csv_comparison,
        file_name="Balancing_Performance_Comparison.csv",
        mime="text/csv"
    )

    csv_fault = fault_data.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Fault Dataset",
        data=csv_fault,
        file_name="SmartBMS_Fault_Dataset.csv",
        mime="text/csv"
    )

# ==============================================
# FOOTER
# ==============================================

st.markdown("---")

st.caption(
    "Smart BMS | Safety-Aware Predictive Cell Balancing "
    "and Fault Detection Framework | MLDL Course Project"
)

