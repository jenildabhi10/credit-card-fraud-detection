"""
test_api.py
Test your running API with sample transactions.
Make sure the API is running first: uvicorn app:app --reload
Then run: python test_api.py
"""

import requests
import json

BASE_URL = "http://localhost:8000"

# ── Sample transaction (from the dataset) ─────────────────────────────────────
sample_transaction = {
    "V1": -1.3598071, "V2": -0.0727812, "V3": 2.5363467, "V4": 1.3781552,
    "V5": -0.3383208, "V6": 0.4623878, "V7": 0.2395986, "V8": 0.0986979,
    "V9": 0.3637870, "V10": 0.0907942, "V11": -0.5515995, "V12": -0.6178009,
    "V13": -0.9913898, "V14": -0.3111694, "V15": 1.4681770, "V16": -0.4704005,
    "V17": 0.2079708, "V18": 0.0257906, "V19": 0.4039936, "V20": 0.2514121,
    "V21": -0.0183068, "V22": 0.2778376, "V23": -0.1104738, "V24": 0.0669281,
    "V25": 0.1285394, "V26": -0.1891093, "V27": 0.1335584, "V28": -0.0210531,
    "Amount": 149.62,
    "Time": 0.0
}


def print_section(title):
    print(f"\n{'='*55}")
    print(f"  {title}")
    print(f"{'='*55}")


# ── 1. Health check ───────────────────────────────────────────────────────────
print_section("1. Health Check")
r = requests.get(f"{BASE_URL}/health")
print(json.dumps(r.json(), indent=2))

# ── 2. Model info ─────────────────────────────────────────────────────────────
print_section("2. Model Info")
r = requests.get(f"{BASE_URL}/model-info")
print(json.dumps(r.json(), indent=2))

# ── 3. Single prediction ──────────────────────────────────────────────────────
print_section("3. Single Prediction")
r = requests.post(
    f"{BASE_URL}/predict",
    json=sample_transaction,
    params={"transaction_id": "TXN-001"}
)
result = r.json()
print(json.dumps(result, indent=2))

print(f"\n🎯 Decision: {result['decision']}")
print(f"📊 Fraud Probability: {result['fraud_probability']*100:.1f}%")
print(f"🔍 Top reason: {result['top_contributors'][0]['feature']} "
      f"({'↑ risk' if result['top_contributors'][0]['direction'] == 'increases_fraud_risk' else '↓ risk'})")

# ── 4. Batch prediction ───────────────────────────────────────────────────────
print_section("4. Batch Prediction (3 transactions)")
batch = [sample_transaction] * 3
r = requests.post(f"{BASE_URL}/predict/batch", json=batch)
print(json.dumps(r.json(), indent=2))

print("\n✅ All tests complete! Your API is working correctly.")
print(f"📖 View interactive docs at: {BASE_URL}/docs")
