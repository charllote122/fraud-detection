"""
Basic API Test for Fraud Detection
Tests single transaction prediction
"""

import requests
import json
import time

# API endpoint
URL = "http://localhost:8000"

# Complete transaction with all V1-V28 features
TRANSACTION = {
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
}


def test_health():
    """Test health endpoint"""
    print("\n" + "=" * 50)
    print("1. TESTING HEALTH ENDPOINT")
    print("=" * 50)

    try:
        response = requests.get(f"{URL}/health", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Health check passed!")
            print(f"   Status: {data['status']}")
            print(f"   Model loaded: {data['model_loaded']}")
            return True
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Cannot connect to API: {e}")
        print(f"\n💡 Make sure API is running:")
        print(f"   python src/api.py")
        return False


def test_prediction():
    """Test single prediction endpoint"""
    print("\n" + "=" * 50)
    print("2. TESTING PREDICTION ENDPOINT")
    print("=" * 50)

    try:
        start_time = time.time()
        response = requests.post(f"{URL}/predict", json=TRANSACTION, timeout=10)
        elapsed_ms = (time.time() - start_time) * 1000

        if response.status_code == 200:
            data = response.json()
            print(f"✅ Prediction successful!")
            print(f"   Response time: {elapsed_ms:.2f}ms")
            print(f"   Is Fraud: {data['is_fraud']}")
            print(
                f"   Fraud Probability: {data['fraud_probability']:.4f} ({data['fraud_probability']*100:.2f}%)"
            )
            print(f"   Risk Level: {data['risk_level']}")
            print(f"   Model Version: {data['model_version']}")
            return True
        else:
            print(f"❌ Prediction failed: {response.status_code}")
            print(f"   Response: {response.text}")
            return False

    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_model_info():
    """Test model info endpoint"""
    print("\n" + "=" * 50)
    print("3. TESTING MODEL INFO")
    print("=" * 50)

    try:
        response = requests.get(f"{URL}/model/info", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Model info retrieved!")
            print(f"   Model Type: {data['model_type']}")
            print(f"   Model Version: {data['model_version']}")
            print(f"   Features: {data['features_expected']}")
            return True
        else:
            print(f"❌ Failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_root():
    """Test root endpoint"""
    print("\n" + "=" * 50)
    print("4. TESTING ROOT ENDPOINT")
    print("=" * 50)

    try:
        response = requests.get(f"{URL}/", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Root endpoint accessible!")
            print(f"   Status: {data['status']}")
            return True
        else:
            print(f"❌ Failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def run_all_tests():
    """Run all tests"""
    print("\n" + "=" * 60)
    print("🔍 FRAUD DETECTION API TEST SUITE")
    print("=" * 60)

    results = {
        "Health Check": test_health(),
        "Root Endpoint": test_root(),
        "Model Info": test_model_info(),
        "Prediction": test_prediction(),
    }

    print("\n" + "=" * 50)
    print("TEST SUMMARY")
    print("=" * 50)

    passed = sum(results.values())
    total = len(results)

    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status}: {test_name}")

    print(f"\n📊 Results: {passed}/{total} tests passed")

    if passed == total:
        print("\n🎉 ALL TESTS PASSED! API is ready for production!")
    else:
        print("\n⚠️ Some tests failed. Please check:")
        print("   1. API is running: python src/api.py")
        print("   2. Model exists: models/fraud_detection_production.pkl")
        print("   3. Port 8000 is available")


if __name__ == "__main__":
    run_all_tests()
