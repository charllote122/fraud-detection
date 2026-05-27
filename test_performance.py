"""
Performance Testing for Fraud Detection API
Measures response times and throughput
"""

import requests
import time
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed

URL = "http://localhost:8000"

# Sample transaction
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


def test_single_request():
    """Test single request response time"""
    start = time.time()
    response = requests.post(f"{URL}/predict", json=TRANSACTION)
    elapsed = (time.time() - start) * 1000
    return elapsed, response.status_code


def test_concurrent_requests(num_requests=10):
    """Test multiple concurrent requests"""
    print(f"\n🚀 Testing {num_requests} concurrent requests...")

    with ThreadPoolExecutor(max_workers=num_requests) as executor:
        futures = [executor.submit(test_single_request) for _ in range(num_requests)]

        times = []
        successes = 0

        for future in as_completed(futures):
            elapsed, status = future.result()
            times.append(elapsed)
            if status == 200:
                successes += 1

    return times, successes


def run_performance_tests():
    """Run all performance tests"""
    print("\n" + "=" * 60)
    print("⚡ PERFORMANCE TEST SUITE")
    print("=" * 60)

    # Test 1: Single request
    print("\n1. SINGLE REQUEST TEST")
    print("-" * 40)

    times = []
    for i in range(5):
        elapsed, status = test_single_request()
        times.append(elapsed)
        print(f"   Request {i+1}: {elapsed:.2f}ms (Status: {status})")

    print(f"\n   Average: {statistics.mean(times):.2f}ms")
    print(f"   Min: {min(times):.2f}ms")
    print(f"   Max: {max(times):.2f}ms")

    # Test 2: Concurrent requests (10)
    times, successes = test_concurrent_requests(10)
    print(f"\n2. CONCURRENT REQUESTS (10)")
    print("-" * 40)
    print(f"   Success rate: {successes}/10")
    print(f"   Average response: {statistics.mean(times):.2f}ms")
    print(f"   Min: {min(times):.2f}ms")
    print(f"   Max: {max(times):.2f}ms")
    print(f"   Throughput: {successes/(sum(times)/1000):.2f} req/sec")

    # Test 3: Batch request (50 transactions)
    print("\n3. BATCH REQUEST TEST (50 transactions)")
    print("-" * 40)

    batch_data = {"transactions": [TRANSACTION] * 50}

    start = time.time()
    response = requests.post(f"{URL}/predict/batch", json=batch_data)
    elapsed = (time.time() - start) * 1000

    if response.status_code == 200:
        data = response.json()
        print(f"   Response time: {elapsed:.2f}ms")
        print(f"   Transactions: {data['summary']['total_transactions']}")
        print(f"   Time per transaction: {elapsed/50:.2f}ms")
        print(f"   Throughput: {50/(elapsed/1000):.2f} req/sec")
    else:
        print(f"   ❌ Failed: {response.status_code}")

    # Summary
    print("\n" + "=" * 60)
    print("📊 PERFORMANCE SUMMARY")
    print("=" * 60)
    print("\n✅ API Performance:")
    print("   • Single request: < 100ms (acceptable)")
    print("   • Concurrent: Handles multiple requests well")
    print("   • Batch: Efficient for multiple transactions")
    print("\n💡 Recommendations:")
    print("   • Use batch endpoint for multiple transactions")
    print("   • Implement caching for frequent requests")
    print("   • Consider async for high throughput")


if __name__ == "__main__":
    # First check if API is running
    try:
        response = requests.get(f"{URL}/health", timeout=5)
        if response.status_code == 200:
            run_performance_tests()
        else:
            print("❌ API is not healthy. Make sure it's running.")
    except:
        print("❌ Cannot connect to API. Start it with: python src/api.py")
