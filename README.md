# 💳 Credit Card Fraud Detection with ML + SHAP + FastAPI

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![ML](https://img.shields.io/badge/ML-XGBoost%20%7C%20Random%20Forest%20%7C%20Logistic%20Regression-green.svg)
![Explainability](https://img.shields.io/badge/Explainability-SHAP-orange.svg)
![API](https://img.shields.io/badge/API-FastAPI-teal.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)

A production-inspired machine learning pipeline that detects fraudulent credit card transactions — with full model explainability using SHAP values and a deployable REST API built with FastAPI.

---

## 📌 Project Highlights

- **284,807 transactions** analyzed with only **0.17% fraud rate** (extreme imbalance)
- Compared **3 ML models**: Logistic Regression, Random Forest, XGBoost
- Applied **SMOTE** to handle class imbalance without data leakage
- Used **SHAP** to explain both global feature importance and individual predictions
- Optimized decision threshold based on **business cost tradeoffs** (FP vs FN)
- Evaluated using **Precision-Recall AUC** — not accuracy (the right metric for imbalanced data)
- **Deployed as a REST API** with FastAPI — single & batch prediction endpoints

---

## 📊 Results

| Model | ROC-AUC | Avg Precision |
|---|---|---|
| Logistic Regression | ~0.97 | ~0.71 |
| Random Forest | ~0.98 | ~0.85 |
| **XGBoost** ✅ | **~0.98** | **~0.87** |

> Results may vary slightly based on random seed and SMOTE sampling.

---

## 🔍 SHAP Explainability

One of the key differentiators of this project is **model interpretability** — critical in finance for regulatory compliance and stakeholder trust.

| Plot | Description |
|---|---|
| `shap_importance.png` | Global feature importance across all predictions |
| `shap_beeswarm.png` | How feature values push predictions higher or lower |
| `shap_waterfall.png` | Step-by-step explanation of a single fraud prediction |

---

## 🚀 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API status |
| GET | `/health` | Model load status |
| GET | `/model-info` | Model details & threshold |
| POST | `/predict` | Single transaction → fraud probability + SHAP explanation |
| POST | `/predict/batch` | Up to 100 transactions at once |

### Sample Response (`POST /predict`)
```json
{
  "transaction_id": "TXN-001",
  "fraud_probability": 0.9312,
  "decision": "FRAUD",
  "confidence": "High",
  "alert_message": "⚠️ Transaction flagged as FRAUD with 93.1% confidence.",
  "top_contributors": [
    { "feature": "V14", "shap_value": 1.832, "direction": "increases_fraud_risk" },
    { "feature": "V17", "shap_value": 1.204, "direction": "increases_fraud_risk" }
  ]
}
```

---

## 🗂️ Project Structure

```
credit-card-fraud-detection/
├── financial_fraud_detection.ipynb   # End-to-end ML pipeline
├── app.py                            # FastAPI app
├── save_model.py                     # Exports trained model artifacts
├── test_api.py                       # API test script
├── requirements.txt                  # Python dependencies
├── .gitignore                        # Excludes dataset & model files
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/jenildabhi10/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Get `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in the root folder.
> Excluded from repo via `.gitignore` due to size (~150MB).

### 4. Run the notebook
```bash
jupyter notebook financial_fraud_detection.ipynb
```

### 5. Save model artifacts
```bash
python save_model.py
```

### 6. Start the API
```bash
uvicorn app:app --reload
```

### 7. Test the API
```bash
python test_api.py
```
Or visit `http://localhost:8000/docs` for the interactive Swagger UI.

---

## 🧠 Key Concepts Demonstrated

- **Class Imbalance Handling** — SMOTE applied only to training data to prevent leakage
- **Model Selection** — Compared 3 classifiers using business-relevant metrics
- **Explainable AI (XAI)** — SHAP TreeExplainer for global and local explanations
- **Threshold Optimization** — Tuned decision boundary to minimize cost of missed fraud
- **Feature Engineering** — Scaled Amount/Time, extracted hour-of-day feature
- **REST API Deployment** — FastAPI with single & batch prediction + health endpoints

---

## 📦 Tech Stack

`Python` `Pandas` `NumPy` `Scikit-learn` `XGBoost` `imbalanced-learn` `SHAP` `FastAPI` `Uvicorn` `Matplotlib` `Seaborn`

---

## 📁 Dataset

- **Source:** [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Credits:** Machine Learning Group, Université Libre de Bruxelles (ULB)
- Features V1–V28 are PCA-transformed for confidentiality. `Amount` and `Time` are original.

---

## 🔮 Future Improvements

- [ ] Build a real-time monitoring dashboard with Streamlit
- [ ] Experiment with Autoencoder-based anomaly detection
- [ ] Add feature drift monitoring over time
- [ ] Containerize with Docker for easy deployment
- [ ] Deploy to cloud (AWS / GCP / Render)

---

## 👤 Author

**Jenil Dabhi**  
[GitHub](https://github.com/jenildabhi10)

---

*If you found this project useful, feel free to ⭐ star the repo!*
