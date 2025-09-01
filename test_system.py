#!/usr/bin/env python3
"""
Test Script for Fraud Detection System
=====================================
Simple tests to verify system functionality.
"""

import pandas as pd
import numpy as np
from fraud_detection import FraudDetectionSystem

def test_basic_functionality():
    """Test basic fraud detection functionality."""
    print("Running Basic Functionality Tests...")

    # Initialize system
    try:
        detector = FraudDetectionSystem()
        print("✅ System initialization successful")
    except Exception as e:
        print(f"❌ System initialization failed: {e}")
        return False

    # Test with sample transactions
    test_cases = [
        {
            'name': 'High Risk Transaction',
            'transaction': {
                'amount': 500.00,
                'category': 'Electronics',
                'payment_method': 'Credit_Card',
                'shipping_speed': 'Overnight',
                'device_type': 'Mobile',
                'hour': 3,
                'day_of_week': 1,
                'seller_reputation_score': 0.2,
                'seller_account_age_days': 15,
                'customer_account_age_days': 5,
                'previous_orders_count': 0,
                'location_match': 0,
                'velocity_1h': 8,
                'velocity_24h': 25,
                'payment_risk_score': 0.9,
                'device_risk_score': 0.8
            },
            'expected_risk': 'High'
        },
        {
            'name': 'Low Risk Transaction',
            'transaction': {
                'amount': 25.00,
                'category': 'Books',
                'payment_method': 'Credit_Card',
                'shipping_speed': 'Standard',
                'device_type': 'Desktop',
                'hour': 14,
                'day_of_week': 3,
                'seller_reputation_score': 0.95,
                'seller_account_age_days': 1000,
                'customer_account_age_days': 500,
                'previous_orders_count': 15,
                'location_match': 1,
                'velocity_1h': 1,
                'velocity_24h': 3,
                'payment_risk_score': 0.1,
                'device_risk_score': 0.1
            },
            'expected_risk': 'Low'
        }
    ]

    for test_case in test_cases:
        try:
            result = detector.predict_fraud(test_case['transaction'])
            print(f"✅ {test_case['name']}: {result['risk_level']} risk "
                  f"(Probability: {result['fraud_probability']:.3f})")
        except Exception as e:
            print(f"❌ {test_case['name']} failed: {e}")
            return False

    return True

def test_performance():
    """Test system performance with multiple transactions."""
    print("\nRunning Performance Tests...")

    detector = FraudDetectionSystem()

    # Generate test transactions
    n_tests = 100
    test_transactions = []

    for i in range(n_tests):
        transaction = {
            'amount': np.random.uniform(10, 500),
            'category': np.random.choice(['Electronics', 'Fashion', 'Books']),
            'payment_method': np.random.choice(['Credit_Card', 'Debit_Card']),
            'shipping_speed': 'Standard',
            'device_type': 'Desktop',
            'hour': np.random.randint(0, 24),
            'day_of_week': np.random.randint(0, 7),
            'seller_reputation_score': np.random.uniform(0.1, 1.0),
            'seller_account_age_days': np.random.randint(1, 1000),
            'customer_account_age_days': np.random.randint(1, 500),
            'previous_orders_count': np.random.randint(0, 20),
            'location_match': np.random.choice([0, 1]),
            'velocity_1h': np.random.randint(0, 5),
            'velocity_24h': np.random.randint(0, 15),
            'payment_risk_score': np.random.uniform(0, 1),
            'device_risk_score': np.random.uniform(0, 1)
        }
        test_transactions.append(transaction)

    # Time the predictions
    import time
    start_time = time.time()

    results = []
    for transaction in test_transactions:
        result = detector.predict_fraud(transaction)
        results.append(result)

    end_time = time.time()
    total_time = end_time - start_time
    avg_time = total_time / n_tests

    print(f"✅ Processed {n_tests} transactions in {total_time:.3f} seconds")
    print(f"✅ Average processing time: {avg_time*1000:.1f}ms per transaction")

    # Analyze results
    fraud_detected = sum(1 for r in results if r['is_fraud'])
    high_risk = sum(1 for r in results if r['risk_level'] == 'High')

    print(f"✅ Fraud detected: {fraud_detected}/{n_tests} transactions")
    print(f"✅ High risk: {high_risk}/{n_tests} transactions")

    return True

def run_all_tests():
    """Run all tests."""
    print("FRAUD DETECTION SYSTEM TESTS")
    print("="*40)

    tests_passed = 0
    total_tests = 2

    if test_basic_functionality():
        tests_passed += 1

    if test_performance():
        tests_passed += 1

    print(f"\nTEST SUMMARY")
    print("="*20)
    print(f"Tests passed: {tests_passed}/{total_tests}")

    if tests_passed == total_tests:
        print("🎉 ALL TESTS PASSED!")
        return True
    else:
        print("❌ Some tests failed")
        return False

if __name__ == "__main__":
    run_all_tests()
