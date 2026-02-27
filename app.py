"""
💳 Fraud Detection API
FastAPI endpoint that takes a transaction and returns:
- Fraud probability
- Decision (fraud / legitimate)
- SHAP explanation of top contributing features
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import numpy as np
import pandas as pd
import pickle
import shap
import uvicorn
from typing import Optional, List

# ── App setup ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="💳 Fraud Detection API",
    description="ML-powered credit card fraud detection with SHAP explainability",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load model & explainer on startup ────────────────────────────────────────
model = None
explainer = None
scaler = None
THRESHOLD = 0.5  # Adjust based on your threshold optimization results

@app.on_event("startup")
def load_model():
    global model, explainer, scaler
    try:
        with open("model.pkl", "rb") as f:
            model = pickle.load(f)
        with open("explainer.pkl", "rb") as f:
            explainer = pickle.load(f)
        with open("scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        print("✅ Model, explainer, and scaler loaded successfully!")
    except FileNotFoundError:
        print("⚠️  Model files not found. Run save_model.py first.")


# ── Request / Response schemas ────────────────────────────────────────────────
class Transaction(BaseModel):
    """
    A single credit card transaction.
    V1-V28 are PCA-transformed features from the dataset.
    Amount is the transaction amount in USD.
    Time is seconds elapsed since first transaction.
    """
    V1: float; V2: float; V3: float; V4: float; V5: float
    V6: float; V7: float; V8: float; V9: float; V10: float
    V11: float; V12: float; V13: float; V14: float; V15: float
    V16: float; V17: float; V18: float; V19: float; V20: float
    V21: float; V22: float; V23: float; V24: float; V25: float
    V26: float; V27: float; V28: float
    Amount: float = Field(..., gt=0, description="Transaction amount in USD")
    Time: float = Field(..., ge=0, description="Seconds since first transaction")

class FeatureContribution(BaseModel):
    feature: str
    shap_value: float
    actual_value: float
    direction: str  # "increases_fraud_risk" | "decreases_fraud_risk"

class PredictionResponse(BaseModel):
    transaction_id: Optional[str]
    fraud_probability: float
    decision: str
    confidence: str
    top_contributors: List[FeatureContribution]
    alert_message: str


# ── Helper functions ──────────────────────────────────────────────────────────
def preprocess(transaction: Transaction) -> pd.DataFrame:
    """Scale Amount and Time, add Hour feature."""
    data = transaction.dict()
    df = pd.DataFrame([data])
    df["Amount_scaled"] = scaler["amount"].transform(df[["Amount"]])
    df["Time_scaled"] = scaler["time"].transform(df[["Time"]])
    df["Hour"] = (df["Time"] % 86400) // 3600
    df.drop(["Amount", "Time"], axis=1, inplace=True)
    return df


def get_confidence(prob: float) -> str:
    if prob >= 0.85 or prob <= 0.15:
        return "High"
    elif prob >= 0.65 or prob <= 0.35:
        return "Medium"
    return "Low"


def get_shap_contributions(df: pd.DataFrame, top_n: int = 5) -> List[FeatureContribution]:
    """Return top N features driving this prediction."""
    shap_vals = explainer.shap_values(df)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]

    feature_names = df.columns.tolist()
    shap_row = shap_vals[0]
    sorted_idx = np.argsort(np.abs(shap_row))[::-1][:top_n]

    return [
        FeatureContribution(
            feature=feature_names[idx],
            shap_value=round(float(shap_row[idx]), 4),
            actual_value=round(float(df.iloc[0, idx]), 4),
            direction="increases_fraud_risk" if shap_row[idx] > 0 else "decreases_fraud_risk"
        )
        for idx in sorted_idx
    ]


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "message": "💳 Fraud Detection API is live!",
        "docs": "/docs",
        "endpoints": ["/predict", "/health", "/model-info"]
    }


@app.get("/health")
def health():
    return {
        "status": "healthy" if model is not None else "model_not_loaded",
        "model_loaded": model is not None,
        "threshold": THRESHOLD
    }


@app.get("/model-info")
def model_info():
    return {
        "model_type": type(model).__name__ if model else "Not loaded",
        "decision_threshold": THRESHOLD,
        "features": 31,
        "explainability": "SHAP TreeExplainer",
        "metric": "Precision-Recall AUC (imbalance-aware)"
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: Transaction, transaction_id: Optional[str] = None):
    """
    Predict whether a transaction is fraudulent.
    Returns fraud probability, decision, and SHAP-based explanation.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run save_model.py first.")

    df = preprocess(transaction)
    prob = float(model.predict_proba(df)[0][1])
    decision = "FRAUD" if prob >= THRESHOLD else "LEGITIMATE"

    alert = (
        f"⚠️ Transaction flagged as FRAUD with {prob*100:.1f}% confidence. Review immediately."
        if decision == "FRAUD"
        else f"✅ Transaction appears LEGITIMATE ({(1-prob)*100:.1f}% confidence)."
    )

    return PredictionResponse(
        transaction_id=transaction_id,
        fraud_probability=round(prob, 4),
        decision=decision,
        confidence=get_confidence(prob),
        top_contributors=get_shap_contributions(df, top_n=5),
        alert_message=alert
    )


@app.post("/predict/batch")
def predict_batch(transactions: List[Transaction]):
    """Predict on multiple transactions at once (max 100)."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    if len(transactions) > 100:
        raise HTTPException(status_code=400, detail="Max 100 transactions per batch.")

    results = []
    for i, t in enumerate(transactions):
        df = preprocess(t)
        prob = float(model.predict_proba(df)[0][1])
        results.append({
            "index": i,
            "fraud_probability": round(prob, 4),
            "decision": "FRAUD" if prob >= THRESHOLD else "LEGITIMATE"
        })

    fraud_count = sum(1 for r in results if r["decision"] == "FRAUD")
    return {
        "total": len(results),
        "fraud_detected": fraud_count,
        "legitimate": len(results) - fraud_count,
        "results": results
    }


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
