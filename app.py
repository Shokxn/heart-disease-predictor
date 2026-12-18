import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Heart Disease Risk Predictor", page_icon="❤️", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

model = load_model()

st.title("❤️ Heart Disease Risk Predictor")
st.write(
    "This app predicts the presence of heart disease using our best machine learning model "
    "(RBF Support Vector Machine, C=0.3, Test Accuracy: 88.3%, ROC-AUC: 0.958) trained on the UCI Cleveland dataset."
)

# Quick demo presets for live exam demonstration
st.subheader("Quick Demo Presets")
col_p1, col_p2 = st.columns(2)

if "preset" not in st.session_state:
    st.session_state.preset = {
        "age": 45, "sex": 0, "cp": 2.0, "trestbps": 120, "chol": 210,
        "fbs": 0, "restecg": 0.0, "thalach": 168, "exang": 0,
        "oldpeak": 0.2, "slope": 1.0, "ca": 0.0, "thal": 3.0
    }

with col_p1:
    if st.button("Load Example 1: Healthy Profile", use_container_width=True):
        st.session_state.preset = {
            "age": 45, "sex": 0, "cp": 2.0, "trestbps": 120, "chol": 210,
            "fbs": 0, "restecg": 0.0, "thalach": 168, "exang": 0,
            "oldpeak": 0.2, "slope": 1.0, "ca": 0.0, "thal": 3.0
        }

with col_p2:
    if st.button("Load Example 2: High-Risk Profile", use_container_width=True):
        st.session_state.preset = {
            "age": 62, "sex": 1, "cp": 4.0, "trestbps": 150, "chol": 285,
            "fbs": 1, "restecg": 2.0, "thalach": 118, "exang": 1,
            "oldpeak": 2.6, "slope": 2.0, "ca": 2.0, "thal": 7.0
        }

p = st.session_state.preset

st.subheader("Patient Clinical Measurements")
c1, c2 = st.columns(2)

with c1:
    age = st.slider("Age (years)", 25, 85, int(p["age"]))
    sex_label = st.selectbox("Sex", ["Female (0)", "Male (1)"], index=int(p["sex"]))
    sex = 1.0 if "Male" in sex_label else 0.0

    cp_options = {
        "1 - Typical Angina": 1.0,
        "2 - Atypical Angina": 2.0,
        "3 - Non-anginal Pain": 3.0,
        "4 - Asymptomatic": 4.0,
    }
    cp_keys = list(cp_options.keys())
    cp_idx = list(cp_options.values()).index(p["cp"])
    cp = cp_options[st.selectbox("Chest Pain Type (cp)", cp_keys, index=cp_idx)]

    trestbps = st.number_input("Resting Blood Pressure (mm Hg)", 80, 220, int(p["trestbps"]))
    chol = st.number_input("Serum Cholesterol (mg/dl)", 100, 600, int(p["chol"]))
    fbs_label = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["No (0)", "Yes (1)"], index=int(p["fbs"]))
    fbs = 1.0 if "Yes" in fbs_label else 0.0

with c2:
    restecg_options = {
        "0 - Normal": 0.0,
        "1 - ST-T Wave Abnormality": 1.0,
        "2 - Left Ventricular Hypertrophy": 2.0,
    }
    restecg_idx = list(restecg_options.values()).index(p["restecg"])
    restecg = restecg_options[st.selectbox("Resting ECG (restecg)", list(restecg_options.keys()), index=restecg_idx)]

    thalach = st.slider("Max Heart Rate Achieved (thalach)", 60, 220, int(p["thalach"]))
    exang_label = st.selectbox("Exercise-Induced Angina (exang)", ["No (0)", "Yes (1)"], index=int(p["exang"]))
    exang = 1.0 if "Yes" in exang_label else 0.0

    oldpeak = st.number_input("ST Depression (oldpeak)", 0.0, 6.5, float(p["oldpeak"]), step=0.1)
    slope_options = {"1 - Upsloping": 1.0, "2 - Flat": 2.0, "3 - Downsloping": 3.0}
    slope_idx = list(slope_options.values()).index(p["slope"])
    slope = slope_options[st.selectbox("ST Slope (slope)", list(slope_options.keys()), index=slope_idx)]

    ca = float(st.selectbox("Major Vessels Colored by Fluoroscopy (ca)", [0, 1, 2, 3], index=int(p["ca"])))
    thal_options = {"3 - Normal": 3.0, "6 - Fixed Defect": 6.0, "7 - Reversible Defect": 7.0}
    thal_idx = list(thal_options.values()).index(p["thal"])
    thal = thal_options[st.selectbox("Thalassemia (thal)", list(thal_options.keys()), index=thal_idx)]

if st.button("Predict", type="primary", use_container_width=True):
    hr_pct_max = thalach / (220.0 - age)
    oldpeak_log = np.log1p(max(oldpeak, 0.0))

    input_df = pd.DataFrame([{
        "age": float(age),
        "sex": sex,
        "cp": cp,
        "trestbps": float(trestbps),
        "chol": float(chol),
        "fbs": fbs,
        "restecg": restecg,
        "thalach": float(thalach),
        "exang": exang,
        "oldpeak": float(oldpeak),
        "slope": slope,
        "ca": ca,
        "thal": thal,
        "hr_pct_max": hr_pct_max,
        "oldpeak_log": oldpeak_log,
    }])

    pred = int(model.predict(input_df)[0])
    prob = float(model.predict_proba(input_df)[0][1])

    st.divider()
    if pred == 1:
        st.error(f"Prediction: Heart Disease Detected (Estimated Risk Probability: {prob:.1%})")
    else:
        st.success(f"Prediction: No Heart Disease Detected (Estimated Risk Probability: {prob:.1%})")