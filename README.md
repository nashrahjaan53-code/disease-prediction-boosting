<div align="center">

# 🩺 DiseaseSense AI

### Intelligent Disease Classification using Gradient Boosting Models

![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-green?style=for-the-badge)
![LightGBM](https://img.shields.io/badge/LightGBM-Gradient_Boosting-orange?style=for-the-badge)
![CatBoost](https://img.shields.io/badge/CatBoost-Classification-yellow?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?style=for-the-badge&logo=streamlit)

An end-to-end Machine Learning project that predicts whether a breast tumor is **Benign** or **Malignant** using three state-of-the-art Gradient Boosting algorithms and compares their performance through interactive visualizations.

</div>

---

# 📌 Project Overview

Early diagnosis plays a crucial role in improving treatment outcomes for breast cancer patients.

This project develops multiple machine learning models capable of classifying tumors based on diagnostic features and compares their predictive performance using industry-standard evaluation metrics.

The application also includes a Streamlit dashboard for real-time predictions and model comparison.

---

# 🚀 Features

- 🔍 Binary Tumor Classification
- ⚡ XGBoost Model
- 🌲 LightGBM Model
- 🚀 CatBoost Model
- 📈 ROC Curve Comparison
- 📊 Confusion Matrix Visualization
- 🎯 Feature Importance Analysis
- 📉 Model Performance Comparison
- 🌐 Interactive Streamlit Dashboard

---

# 📊 Models Used

- XGBoost Classifier
- LightGBM Classifier
- CatBoost Classifier

Each model is trained and evaluated independently before comparing their overall performance.

---

# 📁 Project Structure

```text
DiseaseSense-AI/
│
├── notebook/
│   └── disease_prediction.py
│
├── model/
│   ├── xgboost_model.pkl
│   ├── lightgbm_model.pkl
│   ├── catboost_model.pkl
│   ├── scaler.pkl
│   ├── class_names.pkl
│   ├── disease_name.pkl
│   ├── feature_names.pkl
│   ├── comparison_metrics.png
│   ├── confusion_matrices.png
│   ├── feature_importance.png
│   ├── roc_curves.png
│   └── results_summary.csv
│
├── app.py
├── README.md
└── requirements.txt
```

---

# ⚙️ Installation

```bash
git clone https://github.com/yourusername/DiseaseSense-AI.git

cd DiseaseSense-AI

pip install -r requirements.txt
```

---

# ▶️ Run

Train the models

```bash
python notebook/disease_prediction.py
```

Launch the dashboard

```bash
streamlit run app.py
```

---

# 📈 Model Evaluation

The project compares models using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC Score
- Confusion Matrix

Visual comparisons help determine which boosting algorithm performs best on the dataset.

---

# 🛠 Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- LightGBM
- CatBoost
- Matplotlib
- Seaborn
- Streamlit

---

# 💼 Portfolio Value

This project demonstrates:

- End-to-End Machine Learning Workflow
- Medical Data Classification
- Ensemble Learning Techniques
- Gradient Boosting Algorithms
- Model Evaluation & Comparison
- Interactive Dashboard Development
- Production-ready ML Project Structure

---

<div align="center">

⭐ If you found this project useful, consider giving it a star!

</div>
