"""
Batch Prediction API Test
Tests multiple transactions at once
"""

import requests
import json
import time

URL = "http://localhost:8000"

# Sample transactions (3 different ones)
TRANSACTIONS = [
    {
        "Time": 0,
        "V1": -1.359807,
        "V2": -0.072781,
        "V3": 2.536347,
        "V4": 1.378155,
        "V5": -0.338321,
        "V6": 0.462388,
        "V7": 0.239599,
        "V8": 0.098698,
        "V9": 0.363787,
        "V10": 0.090794,
        "V11": -0.551600,
        "V12": -0.617801,
        "V13": -0.991390,
        "V14": -0.311169,
        "V15": 1.468177,
        "V16": -0.470401,
        "V17": 0.207971,
        "V18": 0.025791,
        "V19": 0.403993,
        "V20": 0.251412,
        "V21": -0.018307,
        "V22": 0.277838,
        "V23": -0.110474,
        "V24": 0.066928,
        "V25": 0.128539,
        "V26": -0.189115,
        "V27": 0.133558,
        "V28": -0.021053,
        "Amount": 149.62,
    },
    {
        "Time": 1,
        "V1": 1.191857,
        "V2": 0.266151,
        "V3": 0.166480,
        "V4": 0.448154,
        "V5": 0.060018,
        "V6": -0.082361,
        "V7": -0.078803,
        "V8": 0.085102,
        "V9": -0.255425,
        "V10": -0.166974,
        "V11": 0.063528,
        "V12": -0.170176,
        "V13": 0.148366,
        "V14": -0.068851,
        "V15": -0.091538,
        "V16": -0.094182,
        "V17": 0.111682,
        "V18": 0.013619,
        "V19": 0.071275,
        "V20": -0.225775,
        "V21": -0.638672,
        "V22": 0.101288,
        "V23": -0.339846,
        "V24": 0.167170,
        "V25": 0.125895,
        "V26": -0.008983,
        "V27": 0.014724,
        "V28": -0.058953,
        "Amount": 2.50,
    },
    {
        "Time": 43200,
        "V1": -2.5,
        "V2": 1.3,
        "V3": -1.8,
        "V4": 0.5,
        "V5": -0.2,
        "V6": 1.1,
        "V7": -0.5,
        "V8": 0.3,
        "V9": -0.1,
        "V10": 0.2,
        "V11": -0.3,
        "V12": 0.4,
        "V13": -0.2,
        "V14": 0.1,
        "V15": -0.1,
        "V16": 0.2,
        "V17": -0.1,
        "V18": 0.0,
        "V19": 0.1,
        "V20": -0.1,
        "V21": 0.2,
        "V22": -0.1,
        "V23": 0.0,
        "V24": 0.1,
        "V25": -0.1,
        "V26": 0.0,
        "V27": 0.1,
        "V28": -0.1,
        "Amount": 5000.00,
    },
]


def test_batch_prediction():
    """Test batch prediction endpoint"""
    print("\n" + "=" * 50)
    print("BATCH PREDICTION TEST")
    print("=" * 50)

    batch_data = {"transactions": TRANSACTIONS}

    try:
        start_time = time.time()
        response = requests.post(f"{URL}/predict/batch", json=batch_data, timeout=30)
        elapsed_ms = (time.time() - start_time) * 1000

        if response.status_code == 200:
            data = response.json()
            print(f"✅ Batch prediction successful!")
            print(f"   Response time: {elapsed_ms:.2f}ms")
            print(f"   Total transactions: {data['summary']['total_transactions']}")
            print(f"   Fraud detected: {data['summary']['fraud_count']}")
            print(f"   Fraud rate: {data['summary']['fraud_rate']*100:.2f}%")

            print(f"\n📊 Individual Results:")
            for i, pred in enumerate(data["predictions"]):
                print(f"   Transaction {i+1}:")
                print(f"      Fraud: {pred['is_fraud']}")
                print(f"      Probability: {pred['fraud_probability']:.4f}")
                print(f"      Risk: {pred['risk_level']}")

            return True
        else:
            print(f"❌ Batch prediction failed: {response.status_code}")
            print(f"   Response: {response.text}")
            return False

    except Exception as e:
        print(f"❌ Error: {e}")
        return False


if __name__ == "__main__":
    test_batch_prediction()
