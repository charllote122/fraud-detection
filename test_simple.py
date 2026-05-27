import requests
import json

url = "http://localhost:8000/predict"

transaction = {
    "Time": 0,
    "Amount": 149.62,
    "V1": -1.359807, "V2": -0.072781, "V3": 2.536347, "V4": 1.378155,
    "V5": -0.338321, "V6": 0.462388, "V7": 0.239599, "V8": 0.098698,
    "V9": 0.363787, "V10": 0.090794, "V11": -0.551600, "V12": -0.617801,
    "V13": -0.991390, "V14": -0.311169, "V15": 1.468177, "V16": -0.470401,
    "V17": 0.207971, "V18": 0.025791, "V19": 0.403993, "V20": 0.251412,
    "V21": -0.018307, "V22": 0.277838, "V23": -0.110474, "V24": 0.066928,
    "V25": 0.128539, "V26": -0.189115, "V27": 0.133558, "V28": -0.021053
}

print("Testing API...")
print(f"Transaction Amount: ${transaction['Amount']}")
print("-" * 40)

try:
    response = requests.post(url, json=transaction, timeout=10)
    print(f"Status Code: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        print("\n✅ SUCCESS!")
        print(f"   Is Fraud: {result['is_fraud']}")
        print(f"   Fraud Probability: {result['fraud_probability']:.4f}")
        print(f"   Risk Level: {result['risk_level']}")
        print(f"   Response Time: {result['processing_time_ms']:.2f}ms")
    else:
        print(f"\n❌ Error: {response.text}")
        
except requests.exceptions.ConnectionError:
    print("\n❌ Cannot connect to API!")
    print("Make sure the API is running: python src/api_simple.py")
except Exception as e:
    print(f"\n❌ Error: {e}")
