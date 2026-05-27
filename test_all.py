"""
Complete Test Suite for Fraud Detection API
Runs all tests and generates a report
"""

import subprocess
import sys
import time


def run_test(script_name):
    """Run a test script and return result"""
    print(f"\n{'='*60}")
    print(f"Running: {script_name}")
    print("=" * 60)

    result = subprocess.run(
        [sys.executable, script_name], capture_output=True, text=True
    )

    if result.returncode == 0:
        print(f"✅ {script_name} PASSED")
        return True
    else:
        print(f"❌ {script_name} FAILED")
        print(f"Error: {result.stderr}")
        return False


def main():
    """Run all test scripts"""
    print("\n" + "=" * 70)
    print("🔍 COMPLETE FRAUD DETECTION API TEST SUITE")
    print("=" * 70)

    # First check if API is running
    import requests

    try:
        response = requests.get("http://localhost:8000/health", timeout=5)
        if response.status_code != 200:
            print("\n❌ API is not responding correctly!")
            print("\n💡 Start the API first:")
            print("   python src/api.py")
            return
    except:
        print("\n❌ Cannot connect to API!")
        print("\n💡 Start the API first:")
        print("   python src/api.py")
        return

    tests = ["test_api.py", "test_batch.py", "test_performance.py"]

    results = {}
    for test in tests:
        results[test] = run_test(test)
        time.sleep(1)  # Brief pause between tests

    # Summary
    print("\n" + "=" * 70)
    print("📊 TEST SUMMARY REPORT")
    print("=" * 70)

    passed = sum(results.values())
    total = len(results)

    for test, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status}: {test}")

    print(f"\n🎯 Overall: {passed}/{total} test suites passed")

    if passed == total:
        print("\n🎉 ALL TESTS PASSED! API IS PRODUCTION READY!")
        print("\n🏆 Your fraud detection system is fully functional!")
    else:
        print("\n⚠️ Some tests failed. Check the output above for details.")


if __name__ == "__main__":
    main()
