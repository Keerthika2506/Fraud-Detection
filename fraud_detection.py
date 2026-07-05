# Import Libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import precision_score, recall_score, roc_auc_score, classification_report

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

# ============================
# Load Dataset
# ============================

data = pd.read_csv("application_data.csv")

print("Dataset Shape:", data.shape)
print(data.head())

# ============================
# Remove Missing Values
# ============================

data = data.dropna()

# ============================
# Convert Categorical Columns
# ============================

data = pd.get_dummies(data, drop_first=True)

# ============================
# Features and Target
# ============================

X = data.drop("TARGET", axis=1)
y = data["TARGET"]

# ============================
# Train-Test Split
# ============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ============================
# Logistic Regression Pipeline
# ============================

lr_pipeline = Pipeline([
    ('smote', SMOTE(random_state=42)),
    ('scaler', StandardScaler()),
    ('model', LogisticRegression(max_iter=1000))
])

lr_pipeline.fit(X_train, y_train)

y_pred_lr = lr_pipeline.predict(X_test)
y_prob_lr = lr_pipeline.predict_proba(X_test)[:, 1]

print("========== Logistic Regression ==========")
print("Precision :", precision_score(y_test, y_pred_lr))
print("Recall    :", recall_score(y_test, y_pred_lr))
print("ROC-AUC   :", roc_auc_score(y_test, y_prob_lr))
print(classification_report(y_test, y_pred_lr))

# ============================
# Random Forest Pipeline
# ============================

rf_pipeline = Pipeline([
    ('smote', SMOTE(random_state=42)),
    ('model', RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

rf_pipeline.fit(X_train, y_train)

y_pred_rf = rf_pipeline.predict(X_test)
y_prob_rf = rf_pipeline.predict_proba(X_test)[:, 1]

print("\n========== Random Forest ==========")
print("Precision :", precision_score(y_test, y_pred_rf))
print("Recall    :", recall_score(y_test, y_pred_rf))
print("ROC-AUC   :", roc_auc_score(y_test, y_prob_rf))
print(classification_report(y_test, y_pred_rf))