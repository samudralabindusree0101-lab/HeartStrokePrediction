


import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Risk Predictor",
    page_icon="🫀",
    layout="centered",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=DM+Serif+Display&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #0f1117;
    color: #e8e8e8;
}

/* ── Header ── */
.hero {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
}
.hero-icon {
    font-size: 3.2rem;
    line-height: 1;
    margin-bottom: .5rem;
    animation: pulse 2.4s ease-in-out infinite;
}
@keyframes pulse {
    0%, 100% { transform: scale(1); }
    50%       { transform: scale(1.08); }
}
.hero h1 {
    font-family: 'DM Serif Display', serif;
    font-size: 2.4rem;
    font-weight: 400;
    color: #ffffff;
    margin: 0 0 .4rem;
    letter-spacing: -.02em;
}
.hero p {
    color: #8a8fa8;
    font-size: .95rem;
    margin: 0;
}

/* ── Section labels ── */
.section-label {
    font-size: .68rem;
    font-weight: 700;
    letter-spacing: .12em;
    text-transform: uppercase;
    color: #e05c5c;
    margin: 2rem 0 .75rem;
    padding-bottom: .4rem;
    border-bottom: 1px solid #1e2130;
}

/* ── Card wrapper ── */
.card {
    background: #161b27;
    border: 1px solid #1e2436;
    border-radius: 14px;
    padding: 1.5rem 1.75rem;
    margin-bottom: 1.2rem;
}

/* ── Input overrides ── */
div[data-testid="stNumberInput"] input,
div[data-testid="stTextInput"] input {
    background: #0f1117 !important;
    border: 1px solid #252b3b !important;
    border-radius: 8px !important;
    color: #e8e8e8 !important;
}
div[data-testid="stSelectbox"] > div > div {
    background: #0f1117 !important;
    border: 1px solid #252b3b !important;
    border-radius: 8px !important;
    color: #e8e8e8 !important;
}
div[data-testid="stSlider"] > div > div > div {
    color: #e05c5c !important;
}

/* ── Predict button ── */
div[data-testid="stButton"] > button {
    width: 100%;
    background: linear-gradient(135deg, #e05c5c 0%, #c0392b 100%);
    color: #ffffff;
    border: none;
    border-radius: 10px;
    padding: .85rem 1rem;
    font-size: 1.05rem;
    font-weight: 600;
    letter-spacing: .02em;
    cursor: pointer;
    transition: opacity .2s, transform .15s;
    margin-top: .5rem;
}
div[data-testid="stButton"] > button:hover {
    opacity: .88;
    transform: translateY(-1px);
}
div[data-testid="stButton"] > button:active {
    transform: translateY(0);
}

/* ── Result banners ── */
.result-danger {
    background: linear-gradient(135deg, #3d1515, #2a0d0d);
    border: 1px solid #7a2020;
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    text-align: center;
    margin-top: 1.5rem;
}
.result-safe {
    background: linear-gradient(135deg, #0d2b1f, #0b2318);
    border: 1px solid #1a6b47;
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    text-align: center;
    margin-top: 1.5rem;
}
.result-icon { font-size: 2.4rem; margin-bottom: .4rem; }
.result-title {
    font-family: 'DM Serif Display', serif;
    font-size: 1.45rem;
    font-weight: 400;
    margin: 0 0 .35rem;
}
.result-danger .result-title { color: #f08080; }
.result-safe .result-title   { color: #52c49a; }
.result-sub { font-size: .88rem; color: #8a8fa8; margin: 0; }

/* ── Disclaimer ── */
.disclaimer {
    font-size: .78rem;
    color: #555b72;
    text-align: center;
    margin-top: 2rem;
    padding-top: 1rem;
    border-top: 1px solid #1a1f2e;
}
</style>
""", unsafe_allow_html=True)


# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model          = joblib.load('KNN_heart.pkl')
    scaler         = joblib.load('scaler.pkl')
    expected_cols  = joblib.load('columns.pkl')
    return model, scaler, expected_cols

model, scaler, expected_columns = load_model()


# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-icon">🫀</div>
    <h1>Heart Risk Predictor</h1>
    <p>Enter your clinical details below — the model returns an instant risk assessment.</p>
</div>
""", unsafe_allow_html=True)


# ── Form ──────────────────────────────────────────────────────────────────────

# — Demographics —
st.markdown('<div class="section-label">Demographics</div>', unsafe_allow_html=True)
with st.container():
    col1, col2 = st.columns(2)
    with col1:
        age = st.slider("Age", 18, 100, 40)
    with col2:
        sex = st.selectbox("Sex", ["Male", "Female"])

# — Symptoms —
st.markdown('<div class="section-label">Symptoms</div>', unsafe_allow_html=True)
col3, col4 = st.columns(2)
with col3:
    chest_pain_type  = st.selectbox(
        "Chest Pain Type",
        ["ATA", "NAP", "ASY", "TA"],
        help="ATA = Atypical Angina · NAP = Non-Anginal Pain · ASY = Asymptomatic · TA = Typical Angina"
    )
    exercise_angina  = st.selectbox("Exercise-Induced Angina", ["N", "Y"])
with col4:
    oldpeak  = st.number_input("Oldpeak (ST Depression)", 0.0, 6.0, 1.0, step=0.1)
    st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

# — Vitals & Labs —
st.markdown('<div class="section-label">Vitals & Labs</div>', unsafe_allow_html=True)
col5, col6 = st.columns(2)
with col5:
    resting_bp   = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
    fasting_bs   = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
with col6:
    cholesterol  = st.number_input("Cholesterol (mg/dL)", 100, 600, 200)
    resting_ecg  = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])

max_hr = st.slider("Max Heart Rate Achieved", 60, 220, 150)


# ── Prediction ────────────────────────────────────────────────────────────────
st.markdown("###")   # spacer

if st.button("Run Prediction"):
    raw_input = {
        "Age":            age,
        "Sex":            sex,
        "ChestPainType":  chest_pain_type,
        "RestingBP":      resting_bp,
        "Cholesterol":    cholesterol,
        "FastingBS":      fasting_bs,
        "RestingECG":     resting_ecg,
        "MaxHR":          max_hr,
        "ExerciseAngina": exercise_angina,
        "Oldpeak":        oldpeak,
        "ST_Slope":       st_slope,
    }

    input_df = pd.DataFrame([raw_input])
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df     = input_df[expected_columns]
    scaled_input = scaler.transform(input_df)
    prediction   = model.predict(scaled_input)[0]

    if prediction == 1:
        st.markdown("""
        <div class="result-danger">
            <div class="result-icon">⚠️</div>
            <p class="result-title">Elevated Risk Detected</p>
            <p class="result-sub">The model indicates a potential risk of heart disease based on your inputs.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="result-safe">
            <div class="result-icon">✅</div>
            <p class="result-title">Low Risk Indicated</p>
            <p class="result-sub">The model does not detect significant risk based on your current inputs.</p>
        </div>
        """, unsafe_allow_html=True)

# ── Disclaimer ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="disclaimer">
    This tool is for educational purposes only and is not a substitute for professional medical advice.<br>
    Always consult a qualified healthcare provider for diagnosis and treatment.
</div>
""", unsafe_allow_html=True)
