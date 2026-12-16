"""
Interactive Streamlit Web App for Wheat-Seeds Variety Prediction
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow import keras

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"

CLASS_NAMES = {0: "Kama", 1: "Rosa", 2: "Canadian"}

PRESETS = {
    "Custom Input": None,
    "Sample Kama": [15.26, 14.84, 0.8710, 5.763, 3.312, 2.221, 5.220],
    "Sample Rosa": [19.15, 16.45, 0.8890, 6.245, 3.815, 3.084, 6.185],
    "Sample Canadian": [11.23, 12.82, 0.8594, 5.089, 2.821, 7.524, 4.957],
}

st.set_page_config(page_title="Wheat-Seeds Classifier (MLOps)", page_icon="🌾", layout="centered")

st.title("🌾 Wheat-Seeds Variety Classifier")
st.markdown(
    "End-to-end Deep Learning (**TensorFlow / Keras**) model deployed for live inference. "
    "Enter the 7 geometric measurements of a wheat kernel—or pick a sample preset—to predict its variety."
)


@st.cache_resource
def load_artifacts():
    model_path = MODELS_DIR / "wheat_seeds_model.keras"
    scaler_path = MODELS_DIR / "scaler.pkl"
    if not model_path.exists() or not scaler_path.exists():
        return None, None
    model = keras.models.load_model(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler


model, scaler = load_artifacts()

if model is None or scaler is None:
    st.error(
        "Trained model artifacts not found in `models/`. "
        "Please run `python src/train.py` first and commit `models/` to your GitHub repository."
    )
    st.stop()

metrics_path = MODELS_DIR / "metrics.json"
if metrics_path.exists():
    with open(metrics_path, "r", encoding="utf-8") as f:
        m = json.load(f)
    st.info(f"**Model Performance:** Test Accuracy = `{m['test_accuracy'] * 100:.2f}%` | Test Loss = `{m['test_loss']:.4f}`")

preset_choice = st.selectbox("Quick Sample Preset (optional)", list(PRESETS.keys()))
defaults = PRESETS[preset_choice] or [14.88, 14.57, 0.8811, 5.554, 3.333, 1.018, 4.956]

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        area = st.number_input("Area", min_value=5.0, max_value=30.0, value=float(defaults[0]), step=0.1)
        perimeter = st.number_input("Perimeter", min_value=5.0, max_value=25.0, value=float(defaults[1]), step=0.1)
        compactness = st.number_input("Compactness", min_value=0.5, max_value=1.0, value=float(defaults[2]), step=0.005, format="%.4f")
        length = st.number_input("Length of Kernel", min_value=3.0, max_value=10.0, value=float(defaults[3]), step=0.05)
    with col2:
        width = st.number_input("Width of Kernel", min_value=1.0, max_value=6.0, value=float(defaults[4]), step=0.05)
        asymmetry = st.number_input("Asymmetry Coefficient", min_value=0.0, max_value=12.0, value=float(defaults[5]), step=0.1)
        groove = st.number_input("Length of Kernel Groove", min_value=3.0, max_value=10.0, value=float(defaults[6]), step=0.05)

    submitted = st.form_submit_button("Predict Wheat Variety", use_container_width=True)

if submitted:
    features = np.array([[area, perimeter, compactness, length, width, asymmetry, groove]])
    features_scaled = scaler.transform(features)
    probs = model.predict(features_scaled, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    pred_label = CLASS_NAMES[pred_idx]

    st.success(f"### Predicted Variety: **{pred_label}** ({probs[pred_idx] * 100:.1f}% confidence)")

    prob_df = pd.DataFrame(
        {"Variety": [CLASS_NAMES[i] for i in range(3)], "Probability": [float(p) for p in probs]}
    ).set_index("Variety")
    st.bar_chart(prob_df)

with st.expander("View Pipeline & Evaluation Visualizations"):
    fig_files = sorted(FIGURES_DIR.glob("*.png"))
    if fig_files:
        for fig_file in fig_files:
            st.image(str(fig_file), caption=fig_file.stem.replace("_", " ").title(), use_container_width=True)
    else:
        st.write("Run `python src/train.py` to generate EDA and evaluation plots.")
