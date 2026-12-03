# train_model.py
# Trains a Random Forest classifier on the wetland dataset

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
import joblib
import matplotlib.pyplot as plt

# Fixed seed for reproducibility
np.random.seed(42)

# --- Step 1: Load data ---
df = pd.read_csv("data/wetland_data.csv")
print("Data loaded. Shape:", df.shape)

# --- Step 2: Define features and target ---
FEATURES = ["wetland_area_ha", "water_quality_index", "threat_score",
            "agri_runoff", "urban_pressure", "drainage_conversion",
            "invasive_species", "climate_water_stress", "year"]

# Encode country as a number
df["country_code"] = LabelEncoder().fit_transform(df["country"])
FEATURES.append("country_code")

X = df[FEATURES]
y = df["health_class"]

# --- Step 3: Train/test split (80% train, 20% test) ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Train size: {X_train.shape}, Test size: {X_test.shape}")

# --- Step 4: Baseline - Logistic Regression ---
print("\n--- Logistic Regression (Baseline) ---")
lr_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000, random_state=42))
])
lr_pipeline.fit(X_train, y_train)
lr_acc = lr_pipeline.score(X_test, y_test)
print(f"Accuracy: {lr_acc:.4f}")

# --- Step 5: Better model - Random Forest ---
print("\n--- Random Forest ---")
rf_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42))
])
rf_pipeline.fit(X_train, y_train)
rf_acc = rf_pipeline.score(X_test, y_test)
print(f"Accuracy: {rf_acc:.4f}")

# --- Step 6: Evaluation ---
print("\n--- Classification Report (Random Forest) ---")
y_pred = rf_pipeline.predict(X_test)
print(classification_report(y_test, y_pred))

print("--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred, labels=["Healthy", "At Risk", "Degraded"]))

# --- Step 7: Feature Importance ---
rf_model = rf_pipeline.named_steps["model"]
importance_df = pd.DataFrame({
    "feature": FEATURES,
    "importance": rf_model.feature_importances_
}).sort_values("importance", ascending=False)

print("\n--- Feature Importance ---")
print(importance_df.round(4))

# Save feature importance chart
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(importance_df["feature"], importance_df["importance"], color="#3498db")
ax.set_title("Feature Importance - Random Forest")
ax.set_xlabel("Importance")
ax.invert_yaxis()
plt.tight_layout()
plt.savefig("docs/chart4_feature_importance.png")
plt.close()
print("Feature importance chart saved!")

# --- Step 8: Save the model ---
joblib.dump(rf_pipeline, "models/wetland_model.joblib")
print("\nModel saved to models/wetland_model.joblib")