import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib, time, os, warnings
warnings.filterwarnings('ignore')

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, classification_report
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

# Create model directory (adjusted path for notebook folder)
os.makedirs("model", exist_ok=True)
print("✅ All libraries imported!")

# Load Diabetes Dataset instead of Cancer
print("\n🩺 Loading Diabetes Dataset...")
diabetes = fetch_openml(data_id=37, as_frame=True)
X = diabetes.data
y = (diabetes.target == 'tested_positive').astype(int)

print(f"\n📊 Dataset: PIMA Indian Diabetes")
print(f"   Samples  : {X.shape[0]}")
print(f"   Features : {X.shape[1]}")
print(f"   Classes  : No Diabetes (0) = {(y==0).sum()} | Diabetes (1) = {(y==1).sum()}")
print(f"   Class Balance: {(y==1).sum()/len(y)*100:.1f}% positive")

# Handle missing values (Diabetes dataset has zeros that should be NaN)
print("\n🔧 Handling missing values...")
# Replace zeros with NaN for specific columns (common in diabetes dataset)
zero_columns = ['glucose', 'bloodpressure', 'skinthickness', 'insulin', 'bmi']
for col in zero_columns:
    if col in X.columns:
        X[col] = X[col].replace(0, np.nan)

# Fill NaN values with median
X = X.fillna(X.median())
print("   ✅ Missing values handled")

print("\n📊 Running EDA...")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle('Diabetes Dataset - Exploratory Data Analysis', fontsize=14, fontweight='bold')

axes[0].bar(['No Diabetes (0)', 'Diabetes (1)'], [(y==0).sum(), (y==1).sum()],
            color=['#2ecc71', '#e74c3c'], edgecolor='black')
axes[0].set_title('Class Distribution', fontweight='bold')
axes[0].set_ylabel('Count')
for i, v in enumerate([(y==0).sum(), (y==1).sum()]):
    axes[0].text(i, v + 3, str(v), ha='center', fontweight='bold')

top_features = X.corrwith(y).abs().nlargest(min(10, X.shape[1])).index
corr = X[top_features].corr()
sns.heatmap(corr, ax=axes[1], cmap='coolwarm', annot=False, square=True)
axes[1].set_title(f'Top {len(top_features)} Feature Correlation', fontweight='bold')
axes[1].tick_params(axis='x', rotation=45, labelsize=7)
axes[1].tick_params(axis='y', rotation=0, labelsize=7)

plt.tight_layout()
plt.savefig('model/eda.png', dpi=150)
plt.close()
print("  ✅ EDA plot saved.")

fig, ax = plt.subplots(figsize=(12, 4))
X.var().nlargest(min(15, X.shape[1])).plot(kind='bar', ax=ax, color='steelblue', edgecolor='black')
ax.set_title(f'Top {min(15, X.shape[1])} Features by Variance', fontsize=13, fontweight='bold')
ax.set_ylabel('Variance')
ax.tick_params(axis='x', rotation=45, labelsize=8)
plt.tight_layout()
plt.savefig('model/feature_variance.png', dpi=150)
plt.close()
print("  ✅ Feature variance plot saved.")

print("\n⚙️ Preprocessing...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
print(f"   Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

print("\n🚀 Training all 3 models...\n")

models = {
    "XGBoost": XGBClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=4,
        use_label_encoder=False, eval_metric='logloss',
        random_state=42, verbosity=0
    ),
    "LightGBM": LGBMClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=4,
        random_state=42, verbose=-1
    ),
    "CatBoost": CatBoostClassifier(
        iterations=200, learning_rate=0.05, depth=4,
        random_seed=42, verbose=0
    )
}

results = {}

for name, model in models.items():
    print(f"   Training {name}...")
    start = time.time()
    model.fit(X_train_sc, y_train)
    train_time = time.time() - start

    y_pred  = model.predict(X_test_sc)
    y_proba = model.predict_proba(X_test_sc)[:, 1]

    acc     = accuracy_score(y_test, y_pred)
    f1      = f1_score(y_test, y_pred)
    auc     = roc_auc_score(y_test, y_proba)
    cv_acc  = cross_val_score(model, X_train_sc, y_train, cv=5, scoring='accuracy').mean()

    results[name] = {
        "model"     : model,
        "y_pred"    : y_pred,
        "y_proba"   : y_proba,
        "accuracy"  : acc,
        "f1"        : f1,
        "roc_auc"   : auc,
        "cv_acc"    : cv_acc,
        "train_time": train_time
    }
    print(f"   ✅ {name} — Acc: {acc*100:.2f}% | F1: {f1:.4f} | AUC: {auc:.4f} | Time: {train_time:.2f}s")

print("\n📋 Results Summary:")
summary = pd.DataFrame({
    name: {
        "Accuracy (%)": f"{v['accuracy']*100:.2f}",
        "F1 Score"    : f"{v['f1']:.4f}",
        "ROC-AUC"     : f"{v['roc_auc']:.4f}",
        "CV Accuracy" : f"{v['cv_acc']*100:.2f}",
        "Train Time(s)": f"{v['train_time']:.2f}"
    }
    for name, v in results.items()
}).T
print(summary.to_string())
summary.to_csv('model/results_summary.csv')

print("\n📈 Generating comparison plots...")
names   = list(results.keys())
colors  = ['#3498db', '#2ecc71', '#e74c3c']

metrics = ['accuracy', 'f1', 'roc_auc', 'cv_acc']
labels  = ['Accuracy', 'F1 Score', 'ROC-AUC', 'CV Accuracy']

fig, axes = plt.subplots(1, 4, figsize=(16, 5))
fig.suptitle('Diabetes Prediction - XGBoost vs LightGBM vs CatBoost', fontsize=14, fontweight='bold')

for i, (metric, label) in enumerate(zip(metrics, labels)):
    vals = [results[n][metric] for n in names]
    bars = axes[i].bar(names, vals, color=colors, edgecolor='black', width=0.5)
    axes[i].set_title(label, fontweight='bold')
    axes[i].set_ylim(min(vals)*0.97, 1.01)
    axes[i].tick_params(axis='x', rotation=15)
    for bar, val in zip(bars, vals):
        axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                     f'{val:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig('model/comparison_metrics.png', dpi=150)
plt.close()
print("  ✅ Metrics comparison plot saved.")

fig, ax = plt.subplots(figsize=(8, 4))
times = [results[n]['train_time'] for n in names]
bars  = ax.bar(names, times, color=colors, edgecolor='black', width=0.4)
ax.set_title('Training Time Comparison (seconds)', fontsize=13, fontweight='bold')
ax.set_ylabel('Time (seconds)')
for bar, t in zip(bars, times):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
            f'{t:.2f}s', ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig('model/training_time.png', dpi=150)
plt.close()
print("  ✅ Training time plot saved.")

fig, ax = plt.subplots(figsize=(8, 6))
for name, color in zip(names, colors):
    fpr, tpr, _ = roc_curve(y_test, results[name]['y_proba'])
    auc_score = results[name]['roc_auc']
    ax.plot(fpr, tpr, color=color, linewidth=2, label=f'{name} (AUC = {auc_score:.4f})')
ax.plot([0,1],[0,1],'k--', linewidth=1, label='Random')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves - Diabetes Prediction', fontsize=13, fontweight='bold')
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig('model/roc_curves.png', dpi=150)
plt.close()
print("  ✅ ROC curves saved.")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('Confusion Matrices - Diabetes Prediction', fontsize=14, fontweight='bold')
for ax, name in zip(axes, names):
    cm = confusion_matrix(y_test, results[name]['y_pred'])
    ConfusionMatrixDisplay(cm, display_labels=['No Diabetes', 'Diabetes']).plot(
        ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(name, fontweight='bold')
plt.tight_layout()
plt.savefig('model/confusion_matrices.png', dpi=150)
plt.close()
print("  ✅ Confusion matrices saved.")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Top 10 Feature Importances - Diabetes', fontsize=14, fontweight='bold')
feature_names = list(X.columns)

for ax, name, color in zip(axes, names, colors):
    model  = results[name]['model']
    if hasattr(model, 'feature_importances_'):
        imp = model.feature_importances_
    else:
        imp = model.get_feature_importance()
    n_features = min(10, len(imp))
    top_idx = np.argsort(imp)[-n_features:]
    ax.barh([feature_names[i] for i in top_idx],
            imp[top_idx], color=color, edgecolor='black')
    ax.set_title(name, fontweight='bold')
    ax.set_xlabel('Importance')
plt.tight_layout()
plt.savefig('model/feature_importance.png', dpi=150)
plt.close()
print("  ✅ Feature importance plots saved.")

print("\n💾 Saving models...")
for name, v in results.items():
    joblib.dump(v['model'], f'model/{name.lower()}_model.pkl')
joblib.dump(scaler, 'model/scaler.pkl')

# Save feature names and class names for app
joblib.dump(feature_names, 'model/feature_names.pkl')
joblib.dump(['No Diabetes', 'Diabetes'], 'model/class_names.pkl')
joblib.dump('Diabetes', 'model/disease_name.pkl')

print("  ✅ All models and scaler saved!")

best = max(results, key=lambda n: results[n]['roc_auc'])
print(f"\n🏆 WINNER by ROC-AUC: {best}!")
print(f"\n{'='*50}")
print("✅ Diabetes Prediction Pipeline Complete! All plots and models saved.")
print(f"{'='*50}")
for name, v in results.items():
    print(f"   {name:10} | Acc: {v['accuracy']*100:.2f}% | F1: {v['f1']:.4f} | AUC: {v['roc_auc']:.4f} | Time: {v['train_time']:.2f}s")
print(f"{'='*50}")