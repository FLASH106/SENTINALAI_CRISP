
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="CRISP Cyber Security",
    page_icon="🛡️",
    layout="wide"
)

# Load saved model
@st.cache_resource
def load_model():

    artifact = joblib.load(
        "models/crisp_model.pkl"
    )

    return artifact["model"], artifact["features"]


st.title("🛡️ CRISP")
st.subheader(
    "AI-Based Cyber Threat Detection System"
)

st.write(
    "Machine learning-based network traffic "
    "analysis and intrusion detection."
)

try:
    model, features = load_model()

except Exception:
    st.error(
        "Model not found. First run train_model.py"
    )
    st.stop()

# Sidebar
st.sidebar.title("CRISP Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Dashboard",
        "Threat Detection",
        "About"
    ]
)

if page == "Dashboard":

    st.header("Network Security Dashboard")

    uploaded_file = st.file_uploader(
        "Upload Network Traffic CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        df = pd.read_csv(
            uploaded_file,
            low_memory=False
        )

        df.columns = df.columns.str.strip()

        # Match uploaded columns with training features
        X = df.reindex(columns=features)

        X = X.apply(
            pd.to_numeric,
            errors="coerce"
        )

        X = X.replace(
            [np.inf, -np.inf],
            np.nan
        )

        # Remove records without usable features
        valid = X.notna().any(axis=1)

        df = df.loc[valid].copy()
        X = X.loc[valid]

        if X.empty:
            st.error(
                "No usable network features found."
            )
            st.stop()

        # Predictions
        predictions = model.predict(X)

        probabilities = model.predict_proba(X)

        attack_index = list(
            model.classes_
        ).index(1)

        attack_probability = (
            probabilities[:, attack_index] * 100
        )

        df["Prediction"] = np.where(
            predictions == 1,
            "Attack",
            "Normal"
        )

        df["Attack Probability"] = (
            attack_probability
        ).round(2)

        # Display results
        total = len(df)

        attack_count = int(
            (predictions == 1).sum()
        )

        normal_count = total - attack_count

        st.subheader("Traffic Statistics")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total Records",
            total
        )

        c2.metric(
            "Normal Traffic",
            normal_count
        )

        c3.metric(
            "Detected Attacks",
            attack_count
        )

        st.divider()

        st.subheader("Traffic Analysis")

        chart = pd.DataFrame({
            "Traffic Type": [
                "Normal",
                "Attack"
            ],
            "Count": [
                normal_count,
                attack_count
            ]
        })

        st.bar_chart(
            chart,
            x="Traffic Type",
            y="Count"
        )

        st.subheader("Detection Results")

        st.dataframe(
            df[
                [
                    "Prediction",
                    "Attack Probability"
                ]
            ],
            use_container_width=True
        )

        # Download report
        report = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Security Report",
            report,
            "crisp_security_report.csv",
            "text/csv"
        )

        if attack_count > 0:

            st.error(
                f"Security Alert: {attack_count} "
                "records classified as attacks!"
            )

        else:

            st.success(
                "No attacks detected in uploaded records."
            )

    else:

        st.info(
            "Upload a network traffic CSV to start detection."
        )

elif page == "Threat Detection":

    st.header("Threat Detection")

    st.write("""
    CRISP uses a trained Random Forest classifier
    to analyse network traffic.

    Normal: Traffic classified as legitimate.

    Attack: Traffic classified as suspicious.
    """)

elif page == "About":

    st.header("About CRISP")

    st.write("""
    CRISP is a machine-learning-based network
    intrusion detection prototype.

    Developed using:

    - Python
    - Random Forest
    - Scikit-learn
    - Streamlit
    - CIC-IDS2017
    """)
