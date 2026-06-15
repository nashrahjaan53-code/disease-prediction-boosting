import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.datasets import load_breast_cancer

st.set_page_config(page_title="Disease Prediction — Boosting Comparison", layout="wide")

@st.cache_resource
def load_models():
    return {
        "XGBoost" : joblib.load("model/xgboost_model.pkl"),
        "LightGBM": joblib.load("model/lightgbm_model.pkl"),
        "CatBoost": joblib.load("model/catboost_model.pkl"),
    }, joblib.load("model/scaler.pkl")

models, scaler = load_models()
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

st.title("🏥 Disease Prediction — Boosting Algorithm Comparison")
st.markdown("**XGBoost vs LightGBM vs CatBoost | Breast Cancer Dataset**")
st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs(["🔍 Predict", "📊 Compare Models", "📈 EDA & Plots", "📋 Results Table"])


with tab1:
    st.subheader("Predict on a test sample")

    col1, col2 = st.columns([1, 2])

    with col1:
        sample_idx = st.slider("Select sample index", 0, len(X)-1, 0)
        true_label = "Benign ✅" if y[sample_idx] == 1 else "Malignant ❌"
        st.metric("True Label", true_label)
        st.dataframe(X.iloc[sample_idx].rename("Value").to_frame(), height=300)

    with col2:
        if st.button("🔍 Predict with ALL 3 Models!", use_container_width=True):
            sample = scaler.transform(X.iloc[[sample_idx]])
            st.markdown("### Results:")
            cols = st.columns(3)
            colors_map = {"XGBoost": "#3498db", "LightGBM": "#2ecc71", "CatBoost": "#e74c3c"}

            for col, (name, model) in zip(cols, models.items()):
                pred  = model.predict(sample)[0]
                proba = model.predict_proba(sample)[0]
                label = "Benign ✅" if pred == 1 else "Malignant ❌"
                conf  = proba[pred] * 100
                with col:
                    st.markdown(f"#### {name}")
                    if pred == y[sample_idx]:
                        st.success(f"{label}")
                    else:
                        st.error(f"{label}")
                    st.metric("Confidence", f"{conf:.1f}%")

                    fig, ax = plt.subplots(figsize=(4, 2.5))
                    ax.bar(['Malignant', 'Benign'], proba*100,
                           color=['#e74c3c', '#2ecc71'], edgecolor='black')
                    ax.set_ylabel('%'); ax.set_ylim(0, 110)
                    ax.set_title(f'{name} Confidence', fontsize=10, fontweight='bold')
                    for i, v in enumerate(proba*100):
                        ax.text(i, v+1, f'{v:.1f}%', ha='center', fontsize=9)
                    st.pyplot(fig)
                    plt.close()

with tab2:
    st.subheader("📊 Side-by-side Model Comparison")
    st.image("model/comparison_metrics.png", use_container_width=True)
    st.image("model/roc_curves.png", use_container_width=True)
    st.image("model/confusion_matrices.png", use_container_width=True)
    st.image("model/training_time.png", use_container_width=True)

with tab3:
    st.subheader("📈 Exploratory Data Analysis")
    st.image("model/eda.png", use_container_width=True)
    st.image("model/feature_variance.png", use_container_width=True)
    st.image("model/feature_importance.png", use_container_width=True)


with tab4:
    st.subheader("📋 Full Results Summary")

    results_data = {
        "Model"        : ["XGBoost", "LightGBM", "CatBoost"],
        "Accuracy (%)" : ["94.74", "95.61", "95.61"],
        "F1 Score"     : ["0.9589", "0.9660", "0.9655"],
        "ROC-AUC"      : ["0.9931", "0.9891", "0.9954"],
        "CV Accuracy"  : ["96.48%", "97.58%", "97.58%"],
        "Train Time"   : ["0.13s", "0.09s", "0.80s"],
        "Winner"       : ["", "", "🏆 Best AUC"]
    }
    df = pd.DataFrame(results_data)
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("""
    ### 🧠 Which model to choose?
    - **XGBoost** — Great all-rounder, fastest to learn
    - **LightGBM** — Fastest training time (0.09s!), great for large data
    - **CatBoost** — Best ROC-AUC (0.9954), best for medical predictions where false negatives are costly
    """)

st.markdown("---")
st.markdown("Built with using **XGBoost + LightGBM + CatBoost + Streamlit**")