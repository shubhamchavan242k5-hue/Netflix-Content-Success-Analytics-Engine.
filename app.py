# ==========================================
# Netflix Content Success Analytics Engine
# Part 1 - Load and Explore Dataset
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression

from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt

# Load Dataset
df = pd.read_csv("Dataset.csv")

print("=" * 60)
print("NETFLIX CONTENT SUCCESS ANALYTICS ENGINE")
print("=" * 60)

print("\n✅ Dataset Loaded Successfully!")

# Shape
print("\nDataset Shape:")
print(df.shape)

# Column Names
print("\nColumns:")
print(df.columns.tolist())

# First 5 Rows
print("\nFirst 5 Rows:")
print(df.head())

# Dataset Information
print("\nDataset Information:")
print(df.info())

# Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Data Types
print("\nData Types:")
print(df.dtypes)

# ==========================================
# PART 2 - Feature Engineering
# ==========================================

from sklearn.preprocessing import LabelEncoder

print("\n" + "=" * 60)
print("FEATURE ENGINEERING")
print("=" * 60)

# Convert date_added to datetime
df["date_added"] = pd.to_datetime(df["date_added"], errors="coerce")

# Extract useful features
df["year_added"] = df["date_added"].dt.year
df["month_added"] = df["date_added"].dt.month

# Fill missing values (if any generated after conversion)
df["year_added"] = df["year_added"].fillna(0).astype(int)
df["month_added"] = df["month_added"].fillna(0).astype(int)

# Movie Duration
df["duration_num"] = (
    df["duration"]
      .str.extract(r'(\d+)')
      .fillna(0)
      .astype(int)
)

# Encode categorical columns
encoder = LabelEncoder()

categorical_columns = [
    "country",
    "rating",
    "listed_in"
]

for col in categorical_columns:
    df[col + "_encoded"] = encoder.fit_transform(df[col])

# Encode target variable
df["type_encoded"] = encoder.fit_transform(df["type"])

print("\nFeature Engineering Completed Successfully!")

print("\nNew Columns Created:")

print([
    "year_added",
    "month_added",
    "duration_num",
    "country_encoded",
    "rating_encoded",
    "listed_in_encoded",
    "type_encoded"
])

print("\nSample Data")

print(df[[
    "type",
    "type_encoded",
    "release_year",
    "year_added",
    "month_added",
    "duration_num"
]].head())
# ==========================================
# PART 3 - MACHINE LEARNING MODELS
# ==========================================

print("\n" + "="*60)
print("TRAINING MACHINE LEARNING MODELS")
print("="*60)

# Features

X = df[[
    "release_year",
    "year_added",
    "month_added",
    "duration_num",
    "country_encoded",
    "rating_encoded",
    "listed_in_encoded"
]]

# Target

y = df["type_encoded"]

# Train Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# ===================================
# Logistic Regression
# ===================================

log_model = LogisticRegression(max_iter=1000)

log_model.fit(X_train, y_train)

log_pred = log_model.predict(X_test)

log_acc = accuracy_score(y_test, log_pred)

# ===================================
# Decision Tree
# ===================================

dt_model = DecisionTreeClassifier(random_state=42)

dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)

dt_acc = accuracy_score(y_test, dt_pred)

# ===================================
# Random Forest
# ===================================

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_acc = accuracy_score(y_test, rf_pred)

print("\nModel Training Completed Successfully!")

# ==========================================
# PART 4 - MODEL COMPARISON
# ==========================================

print("\n" + "="*60)
print("MODEL COMPARISON")
print("="*60)

print(f"\nLogistic Regression Accuracy : {log_acc*100:.2f}%")

print(f"Decision Tree Accuracy       : {dt_acc*100:.2f}%")

print(f"Random Forest Accuracy       : {rf_acc*100:.2f}%")

accuracy_scores = {
    "Logistic Regression": log_acc,
    "Decision Tree": dt_acc,
    "Random Forest": rf_acc
}

best_model = max(
    accuracy_scores,
    key=accuracy_scores.get
)

print("\nBest Model :", best_model)

print("Best Accuracy :", round(accuracy_scores[best_model]*100,2),"%")

# ==========================================
# PART 5 - MODEL EVALUATION
# ==========================================

print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

# Confusion Matrix
cm = confusion_matrix(y_test, rf_pred)

print("\nConfusion Matrix:\n")
print(cm)

# Classification Report
print("\nClassification Report:\n")
print(classification_report(y_test, rf_pred))

# ==========================================
# PART 6 - FEATURE IMPORTANCE
# ==========================================

importance = rf_model.feature_importances_

feature_names = X.columns

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop Important Features\n")

print(importance_df)

# ==========================================
# PART 7 - FEATURE IMPORTANCE GRAPH
# ==========================================

plt.figure(figsize=(10,6))

plt.bar(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xticks(rotation=45)

plt.title("Feature Importance")

plt.tight_layout()

plt.savefig("Outputs/feature_importance.png")

plt.show()

print("\nFeature Importance graph saved.")

# ==========================================
# PART 8 - MODEL COMPARISON GRAPH
# ==========================================

models = [
    "Logistic",
    "Decision Tree",
    "Random Forest"
]

scores = [
    log_acc,
    dt_acc,
    rf_acc
]

plt.figure(figsize=(8,5))

plt.bar(models, scores)

plt.title("Model Accuracy Comparison")

plt.ylabel("Accuracy")

plt.tight_layout()

plt.savefig("Outputs/model_comparison.png")

plt.show()

print("\nModel Comparison graph saved.")

# ==========================================
# MODEL ACCURACY COMPARISON GRAPH
# ==========================================

models = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest"
]

scores = [
    log_acc,
    dt_acc,
    rf_acc
]

plt.figure(figsize=(8,5))

plt.bar(models, scores)

plt.title("Model Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy")

plt.tight_layout()

plt.savefig("Outputs/model_accuracy.png")

plt.show()

print("\nModel Accuracy Graph Saved Successfully!")