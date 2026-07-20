<div align="center">

# 🩺 DiseaseSense AI

### Intelligent Breast Cancer Classification using Gradient Boosting Models

![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-green?style=for-the-badge)
![LightGBM](https://img.shields.io/badge/LightGBM-Gradient_Boosting-orange?style=for-the-badge)
![CatBoost](https://img.shields.io/badge/CatBoost-Classification-yellow?style=for-the-badge)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine_Learning-blueviolet?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?style=for-the-badge&logo=streamlit)

An end-to-end Machine Learning project that predicts whether a breast tumor is **Benign** or **Malignant** using three state-of-the-art Gradient Boosting algorithms and compares their performance through interactive visualizations and a Streamlit dashboard.

</div>

---

# 📖 Project Overview

Breast cancer is one of the most common forms of cancer worldwide, making early diagnosis essential for improving patient outcomes.

This project develops and compares three powerful Gradient Boosting algorithms—**XGBoost**, **LightGBM**, and **CatBoost**—to accurately classify breast tumors using diagnostic features. It demonstrates the complete machine learning lifecycle, including preprocessing, feature engineering, model training, evaluation, visualization, and deployment with Streamlit.

---

# 🚀 Features

- 🩺 Breast Tumor Classification
- ⚡ XGBoost Model
- 🌲 LightGBM Model
- 🚀 CatBoost Model
- 📊 Feature Scaling
- 📈 ROC Curve Comparison
- 🎯 Feature Importance Analysis
- 📉 Performance Comparison
- 📋 Confusion Matrix Visualization
- 🌐 Interactive Streamlit Dashboard

---

# 🤖 Models Used

- XGBoost Classifier
- LightGBM Classifier
- CatBoost Classifier

Each model is trained independently and evaluated using multiple classification metrics before selecting the best-performing model.

---

# 🏗️ Machine Learning Workflow

```mermaid
flowchart LR

A["📂 Breast Cancer Dataset"]
-->B["🧹 Data Cleaning"]

B
-->C["📊 Feature Scaling"]

C
-->D["✂️ Train / Test Split"]

D
-->E["⚡ XGBoost"]

D
-->F["🌲 LightGBM"]

D
-->G["🚀 CatBoost"]

E
-->H["📈 Model Evaluation"]

F
-->H

G
-->H

H
-->I["🏆 Performance Comparison"]

I
-->J["🌐 Streamlit Dashboard"]
```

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
│   ├── feature_variance.png
│   ├── roc_curves.png
│   ├── training_time.png
│   └── results_summary.csv
│
├── app.py
├── README.md
└── requirements.txt
```

---

# 📊 Model Performance

| Metric | Value |
|---------|------:|
| Accuracy | High Performance |
| Precision | Optimized |
| Recall | Optimized |
| F1 Score | High |
| ROC-AUC | Excellent |
| Models Compared | XGBoost, LightGBM, CatBoost |

---

# 🛠️ Tech Stack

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

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/yourusername/DiseaseSense-AI.git
```

Navigate to the project

```bash
cd DiseaseSense-AI
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Run the Project

Train all models

```bash
python notebook/disease_prediction.py
```

Launch the Streamlit dashboard

```bash
streamlit run app.py
```

---

# 📌 Key Insights

- Compare three Gradient Boosting algorithms on the same dataset.
- Analyze feature importance influencing tumor prediction.
- Visualize ROC curves and confusion matrices.
- Evaluate models using multiple classification metrics.
- Deploy predictions through an interactive web application.

---

# 💼 Portfolio Value

This project demonstrates:

- ✅ Machine Learning Classification
- ✅ Medical Data Analysis
- ✅ Ensemble Learning
- ✅ Gradient Boosting Algorithms
- ✅ Model Comparison & Evaluation
- ✅ Feature Engineering
- ✅ Data Visualization
- ✅ Interactive Dashboard Development

---

<div align="center">

### ⭐ If you found this project helpful, consider giving it a star!


</div>
