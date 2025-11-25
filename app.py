

# app.py
import streamlit as st
import pandas as pd
import joblib

# 1. Load model and scaler
model = joblib.load("ann_model.pkl")      # Make sure this file is in the same folder as app.py
scaler = joblib.load("scaler.pkl")
continuous_vars = ["Age", "IPSS", "PV", "NLR", "SII"]

st.set_page_config(page_title="BPH histological inflammation risk calculator", layout="wide")

# 2. Page title
st.title("Online risk calculator for BPH histological inflammation based on an ANN model")
st.write("**For research and educational purposes only; not intended for clinical decision-making.**")

# Two-column layout (inputs on the left, results on the right)
col1, col2 = st.columns(2)

with col1:
    st.subheader("Enter patient information")

    Age = st.number_input("Age (years)", min_value=40, max_value=100, value=65, step=1)
    PV = st.number_input("Prostate volume (PV, mL)", min_value=10.0, max_value=200.0, value=50.0, step=1.0)
    IPSS = st.number_input("IPSS score", min_value=0, max_value=35, value=15, step=1)
    NLR = st.number_input("NLR", min_value=0.0, max_value=20.0, value=2.0, step=0.1)
    SII = st.number_input("SII", min_value=0.0, max_value=5000.0, value=300.0, step=10.0)
    AUR_input = st.selectbox("History of AUR", ["No", "Yes"])

    # Convert AUR to numeric (0/1) if your model uses binary coding
    AUR = 1 if AUR_input == "Yes" else 0

    # Button to start prediction
    predict_btn = st.button("Predict")

with col2:
    st.subheader("Prediction results")

    if predict_btn:
        # 1. Raw input dataframe
        input_df = pd.DataFrame({
            "AUR": [AUR],
            "Age": [Age],
            "IPSS": [IPSS],
            "PV": [PV],
            "NLR": [NLR],
            "SII": [SII],
        })

        # 2. Apply scaling to continuous variables using the SAME scaler as in training
        model_input = input_df.copy()
        model_input[continuous_vars] = scaler.transform(model_input[continuous_vars])

        # 3. Model prediction
        prob = model.predict_proba(model_input)[0, 1]   # probability of outcome = 1
        risk_pct = round(prob * 100, 1)

        st.markdown(f"### Predicted risk of BPH histological inflammation: **{risk_pct}%**")

        # Simple risk stratification (you can adjust thresholds)
        if risk_pct < 30:
            level = "Low risk"
        elif risk_pct < 60:
            level = "Intermediate risk"
        else:
            level = "High risk"

        st.write(f"Risk category: **{level}**")
        st.markdown("---")
        st.write("**Input values and model output (raw values):**")
        input_df["Predicted_Risk"] = prob
        st.dataframe(input_df)
    else:
        st.info("Please enter the patient information on the left and click 'Predict'.")


