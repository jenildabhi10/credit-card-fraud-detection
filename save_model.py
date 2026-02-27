"""
save_model.py
Run this ONCE after training your notebook to save model artifacts.
Place this file in the same folder as your notebook and run:
    python save_model.py
"""

import pickle
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import shap

print("📦 Loading dataset...")
df = pd.read_csv("creditcard.csv")

# ── Preprocessing ─────────────────────────────────────────────────────────────
df_processed = df.copy()

amount_scaler = StandardScaler()
time_scaler = StandardScaler()

df_processed["Amount_scaled"] = amount_scaler.fit_transform(df[["Amount"]])
df_processed["Time_scaled"] = time_scaler.fit_transform(df[["Time"]])
df_processed["Hour"] = (df["Time"] % 86400) // 3600
df_processed.drop(["Amount", "Time"], axis=1, inplace=True)

X = df_processed.drop("Class", axis=1)
y = df_processed["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("⚖️  Applying SMOTE...")
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

# ── Train model ───────────────────────────────────────────────────────────────
print("🤖 Training XGBoost model...")
model = xgb.XGBClassifier(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    random_state=42, eval_metric="logloss", use_label_encoder=False
)
model.fit(X_train_sm, y_train_sm)

# ── SHAP explainer ────────────────────────────────────────────────────────────
print("🔍 Building SHAP explainer...")
explainer = shap.TreeExplainer(model)

# ── Save artifacts ────────────────────────────────────────────────────────────
print("💾 Saving artifacts...")

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("explainer.pkl", "wb") as f:
    pickle.dump(explainer, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump({"amount": amount_scaler, "time": time_scaler}, f)

print("\n✅ Saved:")
print("   model.pkl      — trained XGBoost model")
print("   explainer.pkl  — SHAP TreeExplainer")
print("   scaler.pkl     — Amount & Time scalers")
print("\n🚀 Now run: uvicorn app:app --reload")
