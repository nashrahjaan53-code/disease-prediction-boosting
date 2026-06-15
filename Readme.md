# 🏥 Disease Prediction — XGBoost vs LightGBM vs CatBoost

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=for-the-badge&logo=python)
![XGBoost](https://img.shields.io/badge/XGBoost-brightgreen?style=for-the-badge)
![LightGBM](https://img.shields.io/badge/LightGBM-green?style=for-the-badge)
![CatBoost](https://img.shields.io/badge/CatBoost-red?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-App-ff4b4b?style=for-the-badge&logo=streamlit)

> An end-to-end ML project that predicts whether a tumor is **Malignant or Benign** using 3 Gradient Boosting algorithms — XGBoost, LightGBM, and CatBoost — and compares their performance side by side.

---

## 🎯 What does this project do?

Given 30 features of a tumor (size, texture, smoothness, etc.), the model predicts:
- **Malignant (Cancerous)** ❌
- **Benign (Non-cancerous)** ✅

All 3 boosting algorithms are trained, evaluated, and compared on the same dataset.

---

## 🏆 Results

| Model | Accuracy | F1 Score | ROC-AUC | Train Time |
|-------|----------|----------|---------|------------|
| XGBoost | 94.74% | 0.9589 | 0.9931 | 0.13s |
| LightGBM | 95.61% | 0.9660 | 0.9891 | **0.09s** ⚡ |
| CatBoost | 95.61% | 0.9655 | **0.9954** 🏆 | 0.80s |

**Winner by ROC-AUC → CatBoost 🏆**
**Fastest Training → LightGBM ⚡**

---

## 🧠 Which model to choose?

| Situation | Best Model |
|-----------|-----------|
| Best overall accuracy | LightGBM / CatBoost |
| Fastest training (large data) | LightGBM ⚡ |
| Medical predictions (minimize false negatives) | CatBoost 🏆 |
| General purpose / Kaggle | XGBoost |

---

## ⚙️ ML Pipeline

```
Raw Data (569 samples, 30 features)
        ↓
EDA (class distribution, correlation, variance)
        ↓
Train-Test Split (80/20, stratified)
        ↓
Standard Scaling
        ↓
Train XGBoost + LightGBM + CatBoost
        ↓
Evaluate all 3 (Accuracy, F1, AUC, Speed)
        ↓
Compare with plots (ROC, Confusion Matrix, Feature Importance)
        ↓
Save all 3 models
```

---

## 📁 Project Structure

```
disease-prediction-boosting/
│
├── notebook/
│   └── disease_prediction.py     # Full ML pipeline
│
├── model/
│   ├── xgboost_model.pkl
│   ├── lightgbm_model.pkl
│   ├── catboost_model.pkl
│   ├── scaler.pkl
│   ├── eda.png
│   ├── feature_variance.png
│   ├── comparison_metrics.png
│   ├── roc_curves.png
│   ├── confusion_matrices.png
│   ├── training_time.png
│   ├── feature_importance.png
│   └── results_summary.csv
│
├── app.py                        # Streamlit web app
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run

### Step 1 — Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/disease-prediction-boosting.git
cd disease-prediction-boosting
```

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Run the ML pipeline
```bash
cd notebook
python disease_prediction.py
```

### Step 4 — Launch the app
```bash
cd ..
streamlit run app.py
```

🌐 Opens at: `http://localhost:8501`

---

## 🗂️ Dataset

| Property | Value |
|----------|-------|
| Name | Breast Cancer Wisconsin |
| Source | `sklearn.datasets.load_breast_cancer` |
| Samples | 569 |
| Features | 30 |
| Classes | Malignant (212) / Benign (357) |

---

## 🧰 Tech Stack

- **XGBoost** — Extreme Gradient Boosting
- **LightGBM** — Light Gradient Boosting (Microsoft)
- **CatBoost** — Categorical Boosting (Yandex)
- **Scikit-learn** — Preprocessing & Evaluation
- **Streamlit** — Web App
- **Matplotlib & Seaborn** — Visualizations

---

## 🤔 What I Learned

- How **Gradient Boosting** builds trees sequentially to fix previous errors
- Difference between XGBoost, LightGBM, and CatBoost
- When to use each boosting algorithm
- Comparing ML models using Accuracy, F1, ROC-AUC, and Training Speed
- Building a multi-model comparison Streamlit app

---

Made by Nashrah K (https://github.com/nashrahjaan53-code)

⭐ Star this repo if you found it helpful!