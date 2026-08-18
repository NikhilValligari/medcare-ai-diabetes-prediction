import streamlit as st
import numpy as np
import pandas as pd
import pickle
import random
import uuid
import io
import time

from datetime import datetime
from zoneinfo import ZoneInfo

import plotly.graph_objects as go

from PIL import Image

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)

# -----------------------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------------------

st.set_page_config(
    page_title="MedCare AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# LOAD IMAGES
# =====================================================

banner = Image.open("assets/hospital_banner.png")
doctor = Image.open("assets/doctor.png")
logo = Image.open("assets/logo.png")

# =====================================================
# LOAD MACHINE LEARNING MODEL
# =====================================================

class CompatibleUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "_loss":
            module = "sklearn._loss._loss"
        elif module.startswith("_loss."):
            module = "sklearn." + module
        return super().find_class(module, name)


with open("best_diabetes_model_deploy.pkl", "rb") as model_file:
    model = CompatibleUnpickler(model_file).load()

# =====================================================
# LOAD DATASET FOR ANALYTICS
# =====================================================

try:
    dataset = pd.read_csv("Diabetes project dataset.csv")
except Exception:
    dataset = None

# ----------------------------
# Session State
# ----------------------------

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

if "sample_patient" not in st.session_state:
    st.session_state.sample_patient = None

# =====================================================
# HELPER FUNCTIONS
# =====================================================
def yes_no(value):
    return 1 if value == "Yes" else 0


def gender_value(value):
    return 1 if value == "Male" else 0


def general_health(value):

    mapping = {
        "Excellent": 1,
        "Very Good": 2,
        "Good": 3,
        "Fair": 4,
        "Poor": 5
    }

    return mapping[value]


def age_value(value):

    mapping = {
        "18-24": 1,
        "25-29": 2,
        "30-34": 3,
        "35-39": 4,
        "40-44": 5,
        "45-49": 6,
        "50-54": 7,
        "55-59": 8,
        "60-64": 9,
        "65-69": 10,
        "70-74": 11,
        "75-79": 12,
        "80+": 13
    }

    return mapping[value]

def get_sample_patient(dataset):

    if dataset is None or dataset.empty:
        return None

    row = dataset.iloc[0]

    age_mapping = {
        1: "18-24",
        2: "25-29",
        3: "30-34",
        4: "35-39",
        5: "40-44",
        6: "45-49",
        7: "50-54",
        8: "55-59",
        9: "60-64",
        10: "65-69",
        11: "70-74",
        12: "75-79",
        13: "80+"
    }

    health_mapping = {
        1: "Excellent",
        2: "Very Good",
        3: "Good",
        4: "Fair",
        5: "Poor"
    }

    return {
        "gender": "Male" if int(row["Sex"]) == 1 else "Female",
        "age": age_mapping.get(int(row["Age"]), "18-24"),

        "high_bp": "Yes" if int(row["HighBP"]) == 1 else "No",
        "high_chol": "Yes" if int(row["HighChol"]) == 1 else "No",
        "chol_check": "Yes" if int(row["CholCheck"]) == 1 else "No",

        "bmi": float(row["BMI"]),

        "smoker": "Yes" if int(row["Smoker"]) == 1 else "No",
        "stroke": "Yes" if int(row["Stroke"]) == 1 else "No",
        "heart": "Yes" if int(row["HeartDiseaseorAttack"]) == 1 else "No",

        "activity": "Yes" if int(row["PhysActivity"]) == 1 else "No",
        "fruits": "Yes" if int(row["Fruits"]) == 1 else "No",
        "veggies": "Yes" if int(row["Veggies"]) == 1 else "No",
        "alcohol": "Yes" if int(row["HvyAlcoholConsump"]) == 1 else "No",

        "general": health_mapping.get(int(row["GenHlth"]), "Good"),

        "mental": int(row["MentHlth"]),
        "physical": int(row["PhysHlth"]),

        "walk": "Yes" if int(row["DiffWalk"]) == 1 else "No"
    }


def load_sample_patient_into_widgets(dataset):

    sample_patient = get_sample_patient(dataset)

    if sample_patient is None:
        return False

    # Store complete sample patient
    st.session_state.sample_patient = sample_patient

    # Populate widget states
    st.session_state["gender_input"] = sample_patient["gender"]
    st.session_state["age_input"] = sample_patient["age"]

    st.session_state["high_bp_input"] = sample_patient["high_bp"]
    st.session_state["high_chol_input"] = sample_patient["high_chol"]
    st.session_state["chol_check_input"] = sample_patient["chol_check"]

    st.session_state["bmi_input"] = min(
        max(float(sample_patient["bmi"]), 10.0),
        60.0
    )

    st.session_state["smoker_input"] = sample_patient["smoker"]
    st.session_state["stroke_input"] = sample_patient["stroke"]
    st.session_state["heart_input"] = sample_patient["heart"]

    st.session_state["activity_input"] = sample_patient["activity"]
    st.session_state["fruits_input"] = sample_patient["fruits"]
    st.session_state["veggies_input"] = sample_patient["veggies"]
    st.session_state["alcohol_input"] = sample_patient["alcohol"]

    st.session_state["general_input"] = sample_patient["general"]

    st.session_state["mental_input"] = int(
        min(max(sample_patient["mental"], 0), 30)
    )

    st.session_state["physical_input"] = int(
        min(max(sample_patient["physical"], 0), 30)
    )

    st.session_state["walk_input"] = sample_patient["walk"]

    return True

# =====================================================
# PDF REPORT GENERATOR
# =====================================================

def generate_prediction_report(
    patient_id,
    report_date,
    report_time,
    patient_data,
    prediction,
    risk,
    model_name="Gradient Boosting"
):

    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=(8.5 * inch, 11 * inch),
        rightMargin=45,
        leftMargin=45,
        topMargin=45,
        bottomMargin=45
    )

    styles = getSampleStyleSheet()

    title_style = styles["Title"]
    title_style.alignment = TA_CENTER
    title_style.textColor = colors.HexColor("#0D6EFD")

    heading_style = styles["Heading2"]
    heading_style.textColor = colors.HexColor("#0D6EFD")

    normal_style = styles["BodyText"]

    story = []

    # -------------------------------------------------
    # HEADER
    # -------------------------------------------------

    story.append(
        Paragraph(
            "MedCare AI",
            title_style
        )
    )

    story.append(
        Paragraph(
            "AI Powered Diabetes Prediction System",
            normal_style
        )
    )

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "Diabetes Prediction Report",
            heading_style
        )
    )

    story.append(Spacer(1, 10))

    # -------------------------------------------------
    # REPORT INFORMATION
    # -------------------------------------------------

    report_info = [
        ["Patient ID", patient_id],
        ["Report Date", report_date],
        ["Report Time", report_time],
    ]

    report_table = Table(
        report_info,
        colWidths=[1.7 * inch, 4.8 * inch]
    )

    report_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (0, -1),
             colors.HexColor("#E8F4FD")),

            ("TEXTCOLOR", (0, 0), (0, -1),
             colors.HexColor("#0D6EFD")),

            ("GRID", (0, 0), (-1, -1), 0.5,
             colors.HexColor("#D5E5F2")),

            ("PADDING", (0, 0), (-1, -1), 8),

            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),

            ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
        ])
    )

    story.append(report_table)

    story.append(Spacer(1, 20))

    # -------------------------------------------------
    # PATIENT INFORMATION
    # -------------------------------------------------

    story.append(
        Paragraph(
            "Patient Health Information",
            heading_style
        )
    )

    patient_rows = [
        ["Parameter", "Value"]
    ]

    for key, value in patient_data.items():
        patient_rows.append([
            str(key),
            str(value)
        ])

    patient_table = Table(
        patient_rows,
        colWidths=[3.2 * inch, 3.3 * inch]
    )

    patient_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#0D6EFD")),

            ("TEXTCOLOR", (0, 0), (-1, 0),
             colors.white),

            ("FONTNAME", (0, 0), (-1, 0),
             "Helvetica-Bold"),

            ("GRID", (0, 0), (-1, -1),
             0.5,
             colors.HexColor("#D5E5F2")),

            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [
                 colors.white,
                 colors.HexColor("#F4F9FC")
             ]),

            ("PADDING", (0, 0), (-1, -1), 7),
        ])
    )

    story.append(patient_table)

    story.append(Spacer(1, 20))

    # -------------------------------------------------
    # PREDICTION RESULT
    # -------------------------------------------------

    story.append(
        Paragraph(
            "Prediction Result",
            heading_style
        )
    )

    result_text = (
        "Diabetes / Prediabetes"
        if prediction == 1
        else
        "Non-Diabetic"
    )

    result_rows = [
        ["Prediction", result_text],
        ["Estimated Probability", f"{risk:.2f}%"],
        ["Model", model_name]
    ]

    result_table = Table(
        result_rows,
        colWidths=[2.5 * inch, 4 * inch]
    )

    result_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (0, -1),
             colors.HexColor("#E8F4FD")),

            ("FONTNAME", (0, 0), (0, -1),
             "Helvetica-Bold"),

            ("GRID", (0, 0), (-1, -1),
             0.5,
             colors.HexColor("#D5E5F2")),

            ("PADDING", (0, 0), (-1, -1), 8),
        ])
    )

    story.append(result_table)

    story.append(Spacer(1, 20))

    # -------------------------------------------------
    # INTERPRETATION
    # -------------------------------------------------

    story.append(
        Paragraph(
            "Interpretation",
            heading_style
        )
    )

    interpretation = (
        "The machine learning model classified the submitted "
        "health information as a higher-risk prediction."
        if prediction == 1
        else
        "The machine learning model classified the submitted "
        "health information as a lower-risk prediction."
    )

    story.append(
        Paragraph(
            interpretation,
            normal_style
        )
    )

    story.append(Spacer(1, 25))

    # -------------------------------------------------
    # DISCLAIMER
    # -------------------------------------------------

    story.append(
        Paragraph(
            "<b>Disclaimer</b>",
            heading_style
        )
    )

    story.append(
        Paragraph(
            "This prediction is generated by a machine learning model "
            "and should not be considered a medical diagnosis. "
            "Please consult a qualified healthcare professional "
            "for medical advice.",
            normal_style
        )
    )

    story.append(Spacer(1, 25))

    story.append(
        Paragraph(
            "© 2026 MedCare AI",
            normal_style
        )
    )

    doc.build(story)

    buffer.seek(0)

    return buffer

# =====================================================
# PREDICTION HISTORY PAGE
# =====================================================

def prediction_history_page():

    st.markdown(
        "<h1 style='text-align:center; color:#0B5CAD;'>Prediction History</h1>",
            unsafe_allow_html=True
            )

    st.markdown(
        "<p style='text-align:center; color:#555;'>"
        "Review predictions generated during the current session."
        "</p>",
        unsafe_allow_html=True
    )

    history = st.session_state.prediction_history

    # -------------------------------------------------
    # EMPTY STATE
    # -------------------------------------------------

    if not history:

        st.info(
            "📋 No prediction history available yet. "
            "Run a prediction from the Prediction page to see it here."
        )

        return

    # -------------------------------------------------
    # HISTORY SUMMARY
    # -------------------------------------------------

    total_predictions = len(history)

    non_diabetic_count = sum(
        1
        for record in history
        if record["prediction"] == 0
    )

    diabetes_prediabetes_count = sum(
        1
        for record in history
        if record["prediction"] == 1
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total Predictions",
            total_predictions
        )

    with col2:
        st.metric(
            "🟢 Non-Diabetic",
            non_diabetic_count
        )

    with col3:
        st.metric(
            "🔴 Diabetes / Prediabetes",
            diabetes_prediabetes_count
        )

    st.divider()
    

    # -------------------------------------------------
    # CLEAR HISTORY
    # -------------------------------------------------

    clear_history = st.button(
        "🗑️ Clear Prediction History",
        use_container_width=False
    )

    if clear_history:

        st.session_state.prediction_history = []
        st.session_state.last_prediction = None

        st.success(
            "Prediction history cleared successfully."
        )

        st.rerun()

    st.write("")

    # -------------------------------------------------
    # DISPLAY HISTORY
    # -------------------------------------------------

    for index, record in enumerate(
        reversed(history),
        start=1
    ):

        if record["prediction"] == 0:
            prediction_label = "🟢 Non-Diabetic"
            
        else:
            prediction_label = "🔴 Diabetes / Prediabetes"

        risk = record["risk"]

        with st.container(border=True):

            col1, col2, col3 = st.columns([2.2, 2, 1])

            with col1:

                st.markdown(
                    f"### 🆔 {record['patient_id']}"
                )

                st.caption(
                    f"📅 {record['date']}  •  "
                    f"🕒 {record['time']}"
                )

            with col2:

                st.markdown(
                    f"**Prediction:** {prediction_label}"
                )

                st.markdown(
                    f"**Estimated Probability:** {risk:.2f}%"
                )

            with col3:

                if risk < 40:
                    risk_label = "🟢 Low Risk"
                elif risk < 70:
                    risk_label = "🟡 Moderate Risk"
                else:
                    risk_label = "🔴 High Risk"

                st.metric(
                    "Risk Category",
                    risk_label
                )
            with st.expander(
                "View Patient Details"
            ):

                patient_data = record["patient_data"]

                summary_rows = []

                for key, value in patient_data.items():

                    summary_rows.append({
                        "Parameter": key,
                        "Value": value
                    })

                summary_df = pd.DataFrame(
                    summary_rows
                )

                st.dataframe(
                    summary_df,
                    hide_index=True,
                    use_container_width=True
                )

                st.write("")

                pdf_report = generate_prediction_report(
                    patient_id=record["patient_id"],
                    report_date=record["date"],
                    report_time=record["time"],
                    patient_data=record["patient_data"],
                    prediction=record["prediction"],
                    risk=record["risk"],
                    model_name="Gradient Boosting"
                )

                st.download_button(
                    label="📄 Download This Report",
                    data=pdf_report,
                    file_name=(
                        f"{record['patient_id']}"
                        "_Diabetes_Report.pdf"
                    ),
                    mime="application/pdf",
                    key=f"history_pdf_{index}",
                    use_container_width=True
                )

# =====================================================
# ANALYTICS PAGE
# =====================================================

def analytics_page():

    st.markdown(
    "<h1 style='text-align:center; color:#0B5CAD;'>"
            "Analytics Dashboard"
            "</h1>",
            unsafe_allow_html=True
        )
    st.markdown(
        "<p style='text-align:center; color:#555;'>"
        "Explore patterns and distributions from the project diabetes health indicators dataset."
        "</p>",
        unsafe_allow_html=True
    )

    if dataset is None:
        st.error(
            "Analytics dataset could not be loaded. "
            "Please make sure the CSV file is available."
        )
        return

    # =================================================
    # DATASET OVERVIEW
    # =================================================

    st.markdown("### Dataset Overview")

    total_records = len(dataset)
    total_features = len(dataset.columns) - 1

    diabetes_cases = (dataset["Diabetes_012"] != 0).sum()
    non_diabetes_cases = (dataset["Diabetes_012"] == 0).sum()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "📋 Total Records",
            f"{total_records:,}"
        )

    with col2:
        st.metric(
            "🔢 Input Features",
            total_features
        )

    with col3:
        st.metric(
            "🟢 No Diabetes",
            f"{non_diabetes_cases:,}"
        )

    with col4:
        st.metric(
            "🔴 Diabetes / Prediabetes",
            f"{diabetes_cases:,}"
        )
    st.divider()

    # =================================================
    # OUTCOME DISTRIBUTION
    # =================================================

    st.markdown("### Diabetes Outcome Distribution")

    outcome_counts = dataset["Diabetes_012"].value_counts().sort_index()

    outcome_labels = {
        0: "No Diabetes",
        1: "Prediabetes",
        2: "Diabetes"
    }

    labels = [
        outcome_labels.get(int(value), str(value))
        for value in outcome_counts.index
    ]

    fig_outcome = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=outcome_counts.values,
                text=outcome_counts.values,
                textposition="auto"
            )
        ]
    )

    fig_outcome.update_layout(
        title="Diabetes Outcome Distribution",
        xaxis_title="Outcome",
        yaxis_title="Number of Records",
        height=420,
        margin=dict(
            l=30,
            r=30,
            t=60,
            b=40
        )
    )

    st.plotly_chart(
        fig_outcome,
        use_container_width=True
    )

    st.markdown("#### Outcome Percentages")

    outcome_percentage = (
        dataset["Diabetes_012"]
        .value_counts(normalize=True)
        .sort_index()
        .mul(100)
    )

    percentage_col1, percentage_col2, percentage_col3 = st.columns(3)

    with percentage_col1:
        st.metric(
            "No Diabetes",
            f"{outcome_percentage.get(0, 0):.2f}%"
        )

    with percentage_col2:
        st.metric(
            "Prediabetes",
            f"{outcome_percentage.get(1, 0):.2f}%"
        )

    with percentage_col3:
        st.metric(
            "Diabetes",
            f"{outcome_percentage.get(2, 0):.2f}%"
        )
    st.divider()

    # =================================================
    # BMI DISTRIBUTION
    # =================================================

    st.markdown("### BMI Distribution")

    fig_bmi = go.Figure()

    fig_bmi.add_trace(
        go.Histogram(
            x=dataset["BMI"],
            nbinsx=30
        )
    )

    fig_bmi.update_layout(
        title="BMI Distribution",
        xaxis_title="BMI",
        yaxis_title="Number of Records",
        height=400,
        margin=dict(l=20, r=20, t=60, b=20)
    )

    st.plotly_chart(
        fig_bmi,
        use_container_width=True
    )

    st.divider()

    # =================================================
    # AGE DISTRIBUTION
    # =================================================

    st.markdown("### Age Group Distribution")

    age_counts = dataset["Age"].value_counts().sort_index()

    age_labels = [
        str(int(age))
        for age in age_counts.index
    ]

    fig_age = go.Figure(
        data=[
            go.Bar(
                x=age_labels,
                y=age_counts.values,
                text=age_counts.values,
                textposition="auto"
            )
        ]
    )

    fig_age.update_layout(
        title="Distribution Across Age Groups",
        xaxis_title="Age Group Code",
        yaxis_title="Number of Records",
        height=400,
        margin=dict(l=20, r=20, t=60, b=20)
    )

    st.plotly_chart(
        fig_age,
        use_container_width=True
    )

    st.divider()

    # =================================================
    # HEALTH INDICATORS
    # =================================================

    st.markdown("### Health Indicator Analysis")

    indicator_columns = {
        "High Blood Pressure": "HighBP",
        "High Cholesterol": "HighChol",
        "Current Smoker": "Smoker",
        "Stroke History": "Stroke",
        "Heart Disease": "HeartDiseaseorAttack",
        "Physical Activity": "PhysActivity",
        "Fruit Consumption": "Fruits",
        "Vegetable Consumption": "Veggies",
        "Heavy Alcohol Consumption": "HvyAlcoholConsump",
        "Difficulty Walking": "DiffWalk"
    }

    indicator_names = []
    yes_counts = []

    for display_name, column_name in indicator_columns.items():

        indicator_names.append(display_name)

        yes_counts.append(
            int(dataset[column_name].sum())
        )

    fig_health = go.Figure(
        data=[
            go.Bar(
                x=yes_counts,
                y=indicator_names,
                orientation="h",
                text=yes_counts,
                textposition="auto"
            )
        ]
    )

    fig_health.update_layout(
        title="Health Indicators Reported as Present",
        xaxis_title="Number of Records",
        yaxis_title="Health Indicator",
        height=550,
        margin=dict(l=20, r=20, t=60, b=20)
    )

    st.plotly_chart(
        fig_health,
        use_container_width=True
    )

    st.divider()

    # =================================================
    # GENERAL HEALTH DISTRIBUTION
    # =================================================

    st.markdown("### General Health Distribution")

    health_counts = dataset["GenHlth"].value_counts().sort_index()

    fig_general = go.Figure(
        data=[
            go.Bar(
                x=[
                    str(int(value))
                    for value in health_counts.index
                ],
                y=health_counts.values,
                text=health_counts.values,
                textposition="auto"
            )
        ]
    )

    fig_general.update_layout(
        title="General Health Ratings",
        xaxis_title="General Health Code",
        yaxis_title="Number of Records",
        height=400,
        margin=dict(l=20, r=20, t=60, b=20)
    )

    st.plotly_chart(
        fig_general,
        use_container_width=True
    )

    st.divider()

    # =================================================
    # CORRELATION HEATMAP
    # =================================================

    st.markdown("### Feature Correlation")

    numeric_columns = [
        "Diabetes_012",
        "HighBP",
        "HighChol",
        "CholCheck",
        "BMI",
        "Smoker",
        "Stroke",
        "HeartDiseaseorAttack",
        "PhysActivity",
        "Fruits",
        "Veggies",
        "HvyAlcoholConsump",
        "GenHlth",
        "MentHlth",
        "PhysHlth",
        "DiffWalk",
        "Sex",
        "Age"
    ]

    correlation = dataset[numeric_columns].corr()

    fig_corr = go.Figure(
        data=go.Heatmap(
            z=correlation.values,
            x=correlation.columns,
            y=correlation.columns,
            colorscale="Blues",
            zmin=-1,
            zmax=1
        )
    )

    fig_corr.update_layout(
        title="Correlation Matrix",
        height=750,
        margin=dict(l=20, r=20, t=60, b=20)
    )

    st.plotly_chart(
        fig_corr,
        use_container_width=True
    )

    st.divider()

# =====================================================
# ANALYTICS PAGE
# =====================================================

def model_information_page():
    st.markdown(
        "<h1 style='text-align:center; color:#0B5CAD;'>Model Information</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center; color:#555;'>"
        "Information about the machine learning model used by MedCare AI"
        "</p>",
        unsafe_allow_html=True
    )

    st.divider()

    # -----------------------------------------------------
    # MODEL OVERVIEW
    # -----------------------------------------------------

    st.markdown("### Model Overview")

    col1, col2 = st.columns(2)

    with col1:
        st.info(
            """
            **Model:** Gradient Boosting Classifier

            The trained machine learning model is used to
            generate the diabetes prediction from the health
            information entered by the user.
            """
        )

    with col2:
        st.info(
            """
            **Input Features:** 17

            The model processes 17 health and demographic
            indicators provided through the Patient Health
            Assessment form.
            """
        )

    st.markdown("### Model Details")

    detail_col1, detail_col2, detail_col3 = st.columns(3)

    with detail_col1:
        st.metric("Model", "Gradient Boosting")

    with detail_col2:
        st.metric("Input Features", "17")

    with detail_col3:
        st.metric("Model Accuracy", "81.09%")

    st.divider()

    # -----------------------------------------------------
    # INPUT FEATURES
    # -----------------------------------------------------

    st.markdown("### Input Features")

    features = [
        "High Blood Pressure",
        "High Cholesterol",
        "Cholesterol Check",
        "BMI",
        "Smoking",
        "Stroke",
        "Heart Disease or Attack",
        "Physical Activity",
        "Fruit Consumption",
        "Vegetable Consumption",
        "Heavy Alcohol Consumption",
        "General Health",
        "Mental Health",
        "Physical Health",
        "Difficulty Walking",
        "Sex",
        "Age"
    ]

    feature_col1, feature_col2 = st.columns(2)

    midpoint = (len(features) + 1) // 2

    with feature_col1:
        for i, feature in enumerate(features[:midpoint], start=1):
            st.markdown(f"**{i}.** {feature}")

    with feature_col2:
        for i, feature in enumerate(features[midpoint:], start=midpoint + 1):
            st.markdown(f"**{i}.** {feature}")

    st.divider()

    # -----------------------------------------------------
    # PREDICTION WORKFLOW
    # -----------------------------------------------------

    st.markdown("### Prediction Workflow")

    workflow_col1, workflow_col2, workflow_col3, workflow_col4 = st.columns(4)

    with workflow_col1:
        st.markdown("### 1️⃣")
        st.markdown("**Patient Input**")
        st.caption("Health information is entered through the assessment form.")

    with workflow_col2:
        st.markdown("### 2️⃣")
        st.markdown("**Data Processing**")
        st.caption("The entered values are converted into the model's expected format.")

    with workflow_col3:
        st.markdown("### 3️⃣")
        st.markdown("**Model Prediction**")
        st.caption("The trained Gradient Boosting model generates the prediction.")

    with workflow_col4:
        st.markdown("### 4️⃣")
        st.markdown("**Result**")
        st.caption("The prediction and estimated probability are displayed.")

    st.divider()

    # -----------------------------------------------------
    # PREDICTION OUTPUT
    # -----------------------------------------------------

    st.markdown("### Prediction Output")

    output_col1, output_col2 = st.columns(2)

    with output_col1:
        st.success(
            """
            🟢 **Non-Diabetic**

            Model output: `0`
            """
        )

    with output_col2:
        st.error(
            """
            🔴 **Diabetes / Prediabetes**

            Model output: `1`
            """
        )

    st.caption(
        "The application displays the model output using the "
        "system's configured prediction labels."
    )

    st.divider()

    # -----------------------------------------------------
    # IMPORTANT NOTE
    # -----------------------------------------------------

    st.warning(
        """
        ⚠ **Important:** MedCare AI is a machine learing model.
        The prediction generated by the application should
        not be considered a medical diagnosis.
        """
    )

# =====================================================
# ABOUT PAGE
# =====================================================

def about_page():

    st.markdown(
        "<h1 style='text-align:center; color:#0B5CAD;'>"
        "About MedCare AI"
        "</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center; color:#555;'>"
        "AI Powered Diabetes Prediction System"
        "</p>",
        unsafe_allow_html=True
    )

    st.divider()

    # =================================================
    # PROJECT OVERVIEW
    # =================================================

    st.markdown("### Project Overview")

    st.info(
        """
        **MedCare AI** is a machine learning based diabetes
        prediction application.

        The application accepts health indicators entered by
        the user and uses the trained Gradient Boosting
        model to generate a prediction and estimated probability.
        """
    )

    # =================================================
    # HOW IT WORKS
    # =================================================

    st.markdown("### How It Works")

    steps = [
        (
            "1️⃣",
            "Enter Health Information",
            "Provide the required patient health indicators through "
            "the assessment form."
        ),
        (
            "2️⃣",
            "Prepare Input",
            "The entered values are converted into the format "
            "expected by the trained model."
        ),
        (
            "3️⃣",
            "Generate Prediction",
            "The trained Gradient Boosting model processes the "
            "submitted input features."
        ),
        (
            "4️⃣",
            "View Result",
            "The application displays the model prediction and "
            "estimated probability."
        ),
        (
            "5️⃣",
            "Download Report",
            "A PDF report can be downloaded containing the "
            "prediction information."
        )
    ]

    for icon, title, description in steps:

        with st.container(border=True):

            col1, col2 = st.columns([1, 7])

            with col1:
                st.markdown(f"### {icon}")

            with col2:
                st.markdown(f"**{title}**")
                st.caption(description)

    st.divider()

    # =================================================
    # TECHNOLOGY STACK
    # =================================================

    st.markdown("### Technology Stack")

    tech_col1, tech_col2, tech_col3, tech_col4 = st.columns(4)

    with tech_col1:
        st.markdown("### Python")
        st.caption("Application development")

    with tech_col2:
        st.markdown("### Pandas")
        st.caption("Data handling and analysis")

    with tech_col3:
        st.markdown("### Scikit-learn")
        st.caption("Machine learning")

    with tech_col4:
        st.markdown("### Streamlit")
        st.caption("Web application interface")

    st.divider()

    # =================================================
    # APPLICATION MODULES
    # =================================================

    st.markdown("### Application Modules")

    modules = [
        (
            "Prediction",
            "Enter health information and generate a model prediction."
        ),
        (
            "Model Information",
            "View information about the trained machine learning model."
        ),
        (
            "Prediction History",
            "Review predictions generated during the current session."
        ),
        (
            "Prediction Report",
            "Download a PDF report containing the prediction information."
        )
    ]

    for title, description in modules:

        st.markdown(f"**{title}**")
        st.caption(description)

    st.divider()

    # =================================================
    # DATASET
    # =================================================

    st.markdown("### Dataset")

    if dataset is not None:

        st.success(
            f"Project dataset loaded successfully with "
            f"**{dataset.shape[0]:,} records** and "
            f"**{dataset.shape[1]} columns**."
        )

    else:

        st.warning(
            "The project dataset is currently unavailable."
        )

    st.divider()

    # =================================================
    # PRIVACY & SESSION INFORMATION
    # =================================================

    st.markdown("### Data & Session Information")

    st.info(
        """
        Prediction history is maintained only for the current
        application session.

        Use **Clear Prediction History** on the Prediction
        History page to remove the stored prediction records
        from the current session.
        """
    )

    st.divider()

    # =================================================
    # DISCLAIMER
    # =================================================

    st.markdown("### ⚠️ Disclaimer")

    st.warning(
        """
        The prediction generated by the system should not
        be interpreted as a medical diagnosis or a substitute
        for professional medical advice.
        """
    )

    st.markdown("---")

    st.caption(
        "MedCare AI • Diabetes Prediction System • 2026"
    )

# -----------------------------------------------------
# CUSTOM CSS
# -----------------------------------------------------

st.markdown("""
<style>

/* ================================
   MAIN APPLICATION
   ================================ */

.main {
    background-color: #F4F9FC;
}

h1 {
    color: #0D6EFD;
    font-weight: 700;
}

h2, h3 {
    color: #1E3A5F;
}


/* ================================
   SIDEBAR
   ================================ */

section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E5EAF0;
}

section[data-testid="stSidebar"] > div {
    padding-top: 1.2rem;
    padding-left: 0.6rem;
    padding-right: 0.6rem;
}


/* Sidebar logo */

section[data-testid="stSidebar"] img {
    display: block;
    margin-left: auto;
    margin-right: auto;
    margin-bottom: 12px;
}


/* Hide "Navigation" label */

section[data-testid="stSidebar"]
div[data-testid="stWidgetLabel"] {
    display: none;
}


/* Navigation radio container */

section[data-testid="stSidebar"]
div[role="radiogroup"] {
    gap: 6px;
}


/* Navigation options */

section[data-testid="stSidebar"]
div[role="radiogroup"] label {
    border-radius: 10px;
    padding: 10px 12px;
    margin: 2px 0;
    min-height: 42px;
    cursor: pointer;
    transition: all 0.2s ease;
}


/* Navigation text */

section[data-testid="stSidebar"]
div[role="radiogroup"] label p {
    font-size: 15px;
    font-weight: 500;
    color: #303642;
}


/* Hover */

section[data-testid="stSidebar"]
div[role="radiogroup"] label:hover {
    background-color: #F1F6FD;
}


/* Selected navigation item */

section[data-testid="stSidebar"]
div[role="radiogroup"] label:has(input:checked) {
    background-color: #EAF3FF;
}


/* Selected navigation text */

section[data-testid="stSidebar"]
div[role="radiogroup"] label:has(input:checked) p {
    color: #0D6EFD;
    font-weight: 600;
}


/* Hide radio circles */

section[data-testid="stSidebar"]
div[role="radiogroup"] label > div:first-child {
    display: none;
}
            
/* Sidebar metric styling */
section[data-testid="stSidebar"] [data-testid="stMetricValue"] {
    font-size: 24px !important;
    line-height: 1.2 !important;
}

section[data-testid="stSidebar"] [data-testid="stMetricLabel"] {
    font-size: 14px !important;
}

/* Sidebar divider */

section[data-testid="stSidebar"] hr {
    margin-top: 15px;
    margin-bottom: 15px;
    border-color: #E8EDF3;
}


/* ================================
   BUTTONS
   ================================ */

div.stButton > button {
    background-color: #0D6EFD;
    color: white;
    border-radius: 12px;
    min-height: 50px;
    width: 100%;
    font-size: 18px;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #0056D2;
}

            div.stDownloadButton > button {
    background-color: #0D6EFD !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    height: 48px !important;
    font-size: 16px !important;
    font-weight: 600 !important;
    width: 100% !important;
}

div.stDownloadButton > button:hover {
    background-color: #0B5ED7 !important;
    color: white !important;
}

/* ================================
   METRICS
   ================================ */

div[data-testid="stMetric"] {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# SIDEBAR
# =====================================================

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    # Logo
    st.image("assets/logo.png", width=125)

    st.markdown("---")

    # Navigation
    page = st.radio(
        "Navigation",
        [
            "Prediction",
            "Analytics",
            "Model Information",
            "Prediction History",
            "About"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    # Quick Statistics
    st.markdown("### Quick Statistics")

    if dataset is not None:
        st.metric(
            "Dataset Records",
            f"{len(dataset):,}"
        )

    st.metric("Input Features", "17")
    st.metric("Model", "Gradient Boosting")
    st.metric("Accuracy", "81.09%")

# =====================================================
# PAGE ROUTING
# =====================================================

if page == "Prediction History":
    prediction_history_page()
    st.stop()

if page == "Analytics":
    analytics_page()
    st.stop()

if page == "Model Information":
    model_information_page()
    st.stop()

if page == "About":
    about_page()
    st.stop()

# =====================================================
# HEADER
# =====================================================

col1, col2 = st.columns([1,8])

with col1:
    st.image(logo, width=130)

with col2:

    st.markdown("""
    <h1 style='color:#0D6EFD;
    margin-bottom:-10px;'>
    MedCare AI
    </h1>
    """, unsafe_allow_html=True)

    st.markdown("""
    <h4 style='color:#444444'>
    AI Powered Diabetes Prediction System
    </h4>
    """, unsafe_allow_html=True)

st.divider()

# =====================================================
# HOSPITAL BANNER
# =====================================================

st.image(
    banner,
    use_container_width=True
)

# =====================================================
# HERO SECTION
# =====================================================

st.write("")

left, right = st.columns([1,2])

with left:

    st.image(
        doctor,
        use_container_width=True
    )

with right:

    st.markdown("""
    <h2 style="color:#0D6EFD;">
    Welcome to MedCare AI
    </h2>
    """, unsafe_allow_html=True)

    st.write("""
    MedCare AI is a machine learning-based application
    designed to provide an estimated diabetes prediction
    from the patient's health information.

    The system uses the project's trained Gradient Boosting
    model to process the submitted health indicators and
    present the resulting prediction and estimated probability.
    """)

    feature_col1, feature_col2 = st.columns(2)

    with feature_col1:
        st.markdown("✔ **AI Powered**")
        st.markdown("✔ **CDC Health Dataset**")

    with feature_col2:
        st.markdown("✔ **Gradient Boosting Classifier**")
        st.markdown("✔ **Instant Prediction**")

# =====================================================
# BEFORE YOU BEGIN
# =====================================================

st.markdown("### Before You Begin")

st.caption(
    "A few things to know before starting your assessment"
)

st.markdown(
"""<div style="display:flex; gap:18px; width:100%;">

<div style="
flex:1;
border:1px solid #D9E0E8;
border-radius:12px;
padding:24px;
height:175px;
box-sizing:border-box;
background:#FFFFFF;
">

<div style="
font-size:21px;
font-weight:700;
color:#0D6EFD;
margin-bottom:18px;
">
17 Health Indicators
</div>

<div style="
font-size:15px;
line-height:1.6;
color:#4B5563;
">
The model processes 17 health and demographic indicators provided through the assessment form.
</div>

</div>


<div style="
flex:1;
border:1px solid #D9E0E8;
border-radius:12px;
padding:24px;
height:175px;
box-sizing:border-box;
background:#FFFFFF;
">

<div style="
font-size:21px;
font-weight:700;
color:#16805D;
margin-bottom:18px;
">
Machine Learning Prediction
</div>

<div style="
font-size:15px;
line-height:1.6;
color:#4B5563;
">
The trained Gradient Boosting model processes the submitted health information and generates a prediction.
</div>

</div>


<div style="
flex:1;
border:1px solid #D9E0E8;
border-radius:12px;
padding:24px;
height:175px;
box-sizing:border-box;
background:#FFFFFF;
">

<div style="
font-size:21px;
font-weight:700;
color:#D97706;
margin-bottom:18px;
">
Not a Diagnosis
</div>

<div style="
font-size:15px;
line-height:1.6;
color:#4B5563;
">
The prediction is generated by a machine learning model and should not be considered a medical diagnosis.
</div>

</div>

</div>""",
unsafe_allow_html=True
)

st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)

st.info(
    "Please provide accurate health information for the patient. "
    "The system processes the submitted information using the "
    "trained machine learning model."
)


# =====================================================
# PATIENT INFORMATION
# =====================================================

st.markdown("""
<h2 style="color:#0D6EFD;">
Patient Health Assessment
</h2>
""", unsafe_allow_html=True)

st.caption(
    "Complete the 17 health and demographic inputs below "
    "to generate a prediction."
)


# =====================================================
# QUICK DEMO
# =====================================================

with st.container(border=True):

    demo_col1, demo_col2 = st.columns(
        [4.8, 1.8],
        vertical_alignment="center"
    )

    with demo_col1:
        st.markdown(
            """
            <div style="
                color:#0D6EFD;
                font-size:18px;
                font-weight:700;
                margin-bottom:4px;
            ">
                Quick Demo
            </div>
            """,
            unsafe_allow_html=True
        )

        st.caption(
            "You can enter the patient information manually or load "
            "a sample patient from the project dataset to quickly "
            "demonstrate the prediction workflow."
        )

    with demo_col2:
        load_sample = st.button(
            "Load Sample Patient",
            use_container_width=True
        )

if load_sample:

    if dataset is not None and not dataset.empty:

        if load_sample_patient_into_widgets(dataset):
            st.rerun()

    else:

        st.warning(
            "Sample patient could not be loaded because "
            "the project dataset is unavailable."
        )

st.markdown("### Personal Information")
st.caption("Basic demographic information used by the prediction model.")

col1, col2 = st.columns(2)

with col1:
# =====================================================
# PATIENT ASSESSMENT
# =====================================================

    sample = st.session_state.sample_patient

    gender = st.radio(
    "👤 Gender",
    ["Male", "Female"],
    index=(
        ["Male", "Female"].index(sample["gender"])
        if sample else 0
    ),
    horizontal=True,
    key="gender_input",
    help="Select the patient's biological sex."
)

with col2:

    age_options = [
    "18-24",
    "25-29",
    "30-34",
    "35-39",
    "40-44",
    "45-49",
    "50-54",
    "55-59",
    "60-64",
    "65-69",
    "70-74",
    "75-79",
    "80+"
]

age = st.selectbox(
    "🎂 Age Group",
    age_options,
    index=(
        age_options.index(sample["age"])
        if sample else 0
    ),
    key="age_input",
    help="Choose the patient's current age group."
)

st.divider()

st.markdown("### Medical History")
st.caption("Select the relevant health conditions and medical indicators.")

left,right = st.columns(2)

with left:

    high_bp = st.selectbox(
        "🩸 High Blood Pressure",
        ["No", "Yes"],
        index=(
            ["No", "Yes"].index(sample["high_bp"])
            if sample else 0
            ),

            key="high_bp_input",
                help="Select 'Yes' if the patient has been diagnosed with high blood pressure."
                )

    chol_check = st.selectbox(
    "🧪 Cholesterol Screening Test",
    ["No", "Yes"],
    index=(
        ["No", "Yes"].index(sample["chol_check"])
        if sample else 0
    ),
    key="chol_check_input",
    help="Has the patient had their cholesterol checked by a healthcare provider within the recommended period?"
    )

    stroke = st.selectbox(
    "🧠 Stroke History",
    ["No", "Yes"],
    index=(
        ["No", "Yes"].index(sample["stroke"])
        if sample else 0
    ),
    key="stroke_input",
    help="Select 'Yes' if the patient has a history of stroke."
    )

with right:

    high_chol = st.selectbox(
        "🧬 High Cholesterol",
            ["No", "Yes"],
                index=(
                 ["No", "Yes"].index(sample["high_chol"])
                        if sample else 0
                            ),
    key="high_chol_input",
    help="Select 'Yes' if the patient has high blood cholesterol."
)

    heart = st.selectbox(
    "❤️ Heart Disease",
    ["No", "Yes"],
    index=(
        ["No", "Yes"].index(sample["heart"])
        if sample else 0
    ),
    key="heart_input",
    help="Select 'Yes' if the patient has a history of heart disease or heart attack."
    )

    smoker = st.selectbox(
    "🚬 Current Smoker",
    ["No", "Yes"],
    index=(
        ["No", "Yes"].index(sample["smoker"])
        if sample else 0
    ),
    key="smoker_input",
    help="Select 'Yes' if the patient currently smokes cigarettes or other tobacco products."
    )

st.divider()

st.markdown("### Lifestyle")
st.caption("Provide information about activity, diet, and alcohol consumption.")

left,right = st.columns(2)

with left:

    activity = st.selectbox(
    "🏃 Physical Activity",
    ["Yes", "No"],
    index=(
        ["Yes", "No"].index(sample["activity"])
        if sample else 0
    ),
    key="activity_input",
    help="Select 'Yes' if the patient performs physical activity."
    )

    fruits = st.selectbox(
    "🍎 Fruit Consumption",
    ["Yes", "No"],
    index=(
        ["Yes", "No"].index(sample["fruits"])
        if sample else 0
    ),
    key="fruits_input",
    help="Select 'Yes' if the patient regularly consumes fruits."
    )

with right:

    veggies = st.selectbox(
    "🥦 Vegetable Consumption",
    ["Yes", "No"],
    index=(
        ["Yes", "No"].index(sample["veggies"])
        if sample else 0
    ),
    key="veggies_input",
    help="Select 'Yes' if the patient regularly consumes vegetables."
    )

    alcohol = st.selectbox(
    "🍺 Heavy Alcohol Consumption",
    ["No", "Yes"],
    index=(
        ["No", "Yes"].index(sample["alcohol"])
        if sample else 0
    ),
    key="alcohol_input",
    help="Select 'Yes' if the patient has heavy alcohol consumption."
    )

st.divider()

st.markdown("### Health Status")
st.caption("Provide BMI and recent physical and mental health information.")

left,right = st.columns(2)

with left:

    bmi_default = 25.0

    if sample:
        bmi_default = min(
        max(float(sample["bmi"]), 10.0),
        60.0
    )
    
    bmi = st.number_input(
    "⚖ Body Mass Index (BMI)",
    min_value=10.0,
    max_value=60.0,
    value=bmi_default,
    step=0.1,
    key="bmi_input",
    help="BMI is calculated from height and weight. Typical ranges: Underweight <18.5, Normal 18.5–24.9, Overweight 25–29.9, Obese ≥30."
    )

    health_options = [
    "Excellent",
    "Very Good",
    "Good",
    "Fair",
    "Poor"
]

    general = st.selectbox(
    "🩺 General Health",
    health_options,
    index=(
        health_options.index(sample["general"])
        if sample else 0
    ),
    key="general_input",
    help="Rate the patient's overall health based on their current physical condition."
    )

with right:

    mental = st.slider(
    "🧠 Poor Mental Health (Days)",
    0,
    30,
    sample["mental"] if sample else 2,
    key="mental_input",
    help="Enter the number of days in the past 30 days when the patient's mental health was not good."
    )

    physical = st.slider(
    "💪 Poor Physical Health (Days)",
    0,
    30,
    sample["physical"] if sample else 1,
    key="physical_input",
    help="Enter the number of days in the past 30 days when the patient's physical health was not good."
    )

    walk = st.selectbox(
    "🚶 Difficulty Walking",
    ["No", "Yes"],
    index=(
        ["No", "Yes"].index(sample["walk"])
        if sample else 0
    ),
    key="walk_input",
    help="Select 'Yes' if the patient has serious difficulty walking or climbing stairs."
    )

st.write("")

predict = st.button(
    "Generate Diabetes Prediction",
    type="primary",
    use_container_width=True
)

if predict:

    # =====================================================
    # INPUT VALIDATION
    # =====================================================

    validation_errors = []

    # Model availability check
    if model is None:
        validation_errors.append(
            "The trained diabetes prediction model is unavailable."
        )

    # BMI validation
    if not np.isfinite(float(bmi)):
        validation_errors.append(
            "BMI must be a valid numeric value."
        )
    elif bmi < 10.0 or bmi > 60.0:
        validation_errors.append(
            "BMI must be between 10 and 60."
        )

    # Mental health validation
    if mental < 0 or mental > 30:
        validation_errors.append(
            "Poor Mental Health Days must be between 0 and 30."
        )

    # Physical health validation
    if physical < 0 or physical > 30:
        validation_errors.append(
            "Poor Physical Health Days must be between 0 and 30."
        )

    # General health validation
    if general not in [
        "Excellent",
        "Very Good",
        "Good",
        "Fair",
        "Poor"
    ]:
        validation_errors.append(
            "Please select a valid General Health value."
        )

    # Age validation
    if age not in age_options:
        validation_errors.append(
            "Please select a valid Age Group."
        )

    # Gender validation
    if gender not in ["Male", "Female"]:
        validation_errors.append(
            "Please select a valid Gender."
        )

    # -----------------------------------------------------
    # Stop prediction if validation fails
    # -----------------------------------------------------

    if validation_errors:

        st.error("⚠️ Please correct the following inputs:")

        for error in validation_errors:
            st.write(f"• {error}")

        st.stop()


    # =====================================================
    # MODEL PREDICTION
    # =====================================================
        st.info(
        "All patient inputs have been validated. "
        "Running the trained Gradient Boosting model..."
    )
        
    with st.spinner("Analyzing patient information..."):

        time.sleep(1)

        progress = st.progress(0)

        for i in range(100):

            progress.progress(i + 1)

            time.sleep(0.003)

        progress.empty()

    # -----------------------------------------
    # Create Input Array
    # -----------------------------------------

    patient = np.array([[

        yes_no(high_bp),
        yes_no(high_chol),
        yes_no(chol_check),
        bmi,
        yes_no(smoker),
        yes_no(stroke),
        yes_no(heart),
        yes_no(activity),
        yes_no(fruits),
        yes_no(veggies),
        yes_no(alcohol),
        general_health(general),
        mental,
        physical,
        yes_no(walk),
        gender_value(gender),
        age_value(age)

    ]])

    # -----------------------------------------
    # Prediction
    # -----------------------------------------

    prediction = model.predict(patient)[0]
    probability = model.predict_proba(patient)[0][1]

    # =====================================================
    # PATIENT DETAILS
    # =====================================================

    report_datetime = datetime.now(ZoneInfo("Asia/Kolkata"))

    patient_id = f"MCAI-{report_datetime.strftime('%Y%m%d')}-{random.randint(10000,99999)}"

    report_date = report_datetime.strftime("%d %B %Y")
    report_time = report_datetime.strftime("%I:%M %p")
    # =====================================================
    # PATIENT DATA FOR REPORT & HISTORY
    # =====================================================

    patient_data = {
        "Gender": gender,
        "Age Group": age,
        "High Blood Pressure": high_bp,
        "High Cholesterol": high_chol,
        "Cholesterol Screening": chol_check,
        "BMI": f"{bmi:.1f}",
        "Current Smoker": smoker,
        "Stroke History": stroke,
        "Heart Disease": heart,
        "Physical Activity": activity,
        "Fruit Consumption": fruits,
        "Vegetable Consumption": veggies,
        "Heavy Alcohol Consumption": alcohol,
        "General Health": general,
        "Poor Mental Health Days": mental,
        "Poor Physical Health Days": physical,
        "Difficulty Walking": walk
    }

    # =====================================================
    # SAVE PREDICTION TO SESSION HISTORY
    # =====================================================

    history_record = {
        "patient_id": patient_id,
        "date": report_date,
        "time": report_time,
        "prediction": int(prediction),
        "risk": float(probability * 100),
        "patient_data": patient_data
    }

    st.session_state.last_prediction = history_record

    # Prevent accidental duplicate entries
    existing_ids = {
        record["patient_id"]
        for record in st.session_state.prediction_history
        }

    if patient_id not in existing_ids:
        st.session_state.prediction_history.append(
        history_record
        )

        # =====================================================
        # PREDICTION RESULT
        # =====================================================

        st.write("")
        st.divider()

        st.markdown("## Diabetes Risk Assessment Report")

        st.success("Prediction completed successfully.")


        # =====================================================
        # RISK CALCULATION
        # =====================================================

        risk = probability * 100

        if risk < 40:
            risk_category = "Low Risk"
            risk_description = "Probability below 40%"
        elif risk < 70:
            risk_category = "Moderate Risk"
            risk_description = "Probability between 40% and 70%"
        else:
            risk_category = "High Risk"
            risk_description = "Probability above 70%"


        # =====================================================
        # PREDICTION CLASSIFICATION
        # =====================================================

        if prediction == 0:

            result_label = "Non-Diabetic"

            result_message = (
                "The model classified the submitted health "
                "information as Non-Diabetic."
            )

        else:

            result_label = "Diabetes / Prediabetes"

            result_message = (
                "The model classified the submitted health "
                "information as Diabetes / Prediabetes."
            )

        # =====================================================
        # AI PREDICTION RESULT
        # =====================================================

        st.markdown("### AI Prediction Result")

        if prediction == 0:

            st.success(
                f"**{result_label.upper()}**\n\n"
                f"{result_message}"
            )

        else:

            st.error(
                f"**{result_label.upper()}**\n\n"
                f"{result_message}"
            )

        # =====================================================
        # ESTIMATED PROBABILITY
        # =====================================================

        st.markdown("### Estimated Probability")

        with st.container(border=True):

            probability_col1, probability_col2 = st.columns([1, 4])

            with probability_col1:

                st.caption("Model Probability")

                st.markdown(
                    f"### {risk:.2f}%"
                )

            with probability_col2:

                st.caption("Probability Level")

                st.progress(
                    min(max(risk / 100, 0.0), 1.0)
                )

                st.caption(
                    f"{risk_category} · {risk_description}"
                )


        # =====================================================
        # REPORT INFORMATION
        # =====================================================

        st.markdown("### Report Information")

        info_col1, info_col2, info_col3 = st.columns(3)

        with info_col1:
            st.caption("Patient ID")
            st.write(f"**{patient_id}**")

        with info_col2:
            st.caption("Report Date")
            st.write(f"**{report_date}**")

        with info_col3:
            st.caption("Report Time")
            st.write(f"**{report_time}**")

        # =====================================================
        # PREDICTION SUMMARY
        # =====================================================

        summary_col1, summary_col2, summary_col3 = st.columns(3)

        with summary_col1:
            st.caption("Prediction")
            st.write(f"**{result_label}**")

        with summary_col2:
            st.caption("Estimated Probability")
            st.write(f"**{risk:.2f}%**")

        with summary_col3:
            st.caption("Risk Category")
            st.write(f"**{risk_category}**")


        # =====================================================
        # DOWNLOAD PREDICTION REPORT
        # =====================================================

        st.markdown("### Prediction Report")

        pdf_report = generate_prediction_report(
            patient_id=patient_id,
            report_date=report_date,
            report_time=report_time,
            patient_data=patient_data,
            prediction=prediction,
            risk=risk,
            model_name="Gradient Boosting"
        )

        st.download_button(
            label="Download Prediction Report",
            data=pdf_report,
            file_name=f"{patient_id}_Diabetes_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )

        # =====================================================
        # IMPORTANT INFORMATION
        # =====================================================

        st.warning(
            "This prediction is generated by a machine learning model. "
            "It should not be considered a medical diagnosis or a "
            "substitute for professional medical advice."
        )
st.divider()

st.markdown("""
<center>

© 2026 MedCare AI

Machine Learning Based Diabetes Prediction System

</center>

""", unsafe_allow_html=True)
