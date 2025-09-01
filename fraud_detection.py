#!/usr/bin/env python3
"""
E-commerce Fraud Detection System
=================================
A comprehensive fraud detection system for e-commerce transactions using
pattern recognition and machine learning algorithms.

Author: AI Assistant
Date: September 2025
"""

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

class FraudDetectionSystem:
    """
    Main fraud detection system class.
    """

    def __init__(self, model_path='fraud_detection_model.pkl'):
        """Initialize the fraud detection system."""
        self.model_artifacts = joblib.load(model_path)
        self.model = self.model_artifacts['best_model']
        self.scaler = self.model_artifacts['scaler']
        self.label_encoders = self.model_artifacts['label_encoders']
        self.feature_columns = self.model_artifacts['feature_columns']

    def preprocess_transaction(self, transaction_data):
        """
        Preprocess a single transaction or batch of transactions.

        Args:
            transaction_data (dict or pd.DataFrame): Transaction data

        Returns:
            np.array: Scaled features ready for prediction
        """
        # Convert to DataFrame if needed
        if isinstance(transaction_data, dict):
            df = pd.DataFrame([transaction_data])
        else:
            df = transaction_data.copy()

        # Feature Engineering (same as training)
        df['amount_log'] = np.log1p(df['amount'])
        df['amount_zscore'] = (df['amount'] - df['amount'].mean()) / df['amount'].std()
        df['velocity_ratio'] = df['velocity_1h'] / (df['velocity_24h'] + 1)
        df['high_velocity'] = ((df['velocity_1h'] > 2) | (df['velocity_24h'] > 10)).astype(int)
        df['combined_risk'] = (df['payment_risk_score'] + df['device_risk_score']) / 2
        df['high_risk'] = (df['combined_risk'] > 0.5).astype(int)
        df['new_customer'] = (df['customer_account_age_days'] < 30).astype(int)
        df['new_seller'] = (df['seller_account_age_days'] < 90).astype(int)
        df['low_reputation'] = (df['seller_reputation_score'] < 0.5).astype(int)
        df['inexperienced_customer'] = (df['previous_orders_count'] < 2).astype(int)
        df['unusual_hour'] = ((df['hour'] < 6) | (df['hour'] > 22)).astype(int)
        df['weekend'] = (df['day_of_week'].isin([5, 6])).astype(int)
        df['amount_reputation_ratio'] = df['amount'] / (df['seller_reputation_score'] + 0.01)
        df['risk_location_interaction'] = df['combined_risk'] * (1 - df['location_match'])

        # Encode categorical variables
        for col in ['category', 'payment_method', 'shipping_speed', 'device_type']:
            if col in df.columns:
                df[f'{col}_encoded'] = self.label_encoders[col].transform(df[col])

        # Select features
        X = df[self.feature_columns]

        # Scale features
        X_scaled = self.scaler.transform(X)

        return X_scaled

    def predict_fraud(self, transaction_data):
        """
        Predict if a transaction is fraudulent.

        Args:
            transaction_data (dict or pd.DataFrame): Transaction data

        Returns:
            dict: Prediction results with probability and risk score
        """
        X_scaled = self.preprocess_transaction(transaction_data)

        # Make prediction
        prediction = self.model.predict(X_scaled)[0]
        probability = self.model.predict_proba(X_scaled)[0][1]

        # Risk level classification
        if probability < 0.1:
            risk_level = "Low"
        elif probability < 0.5:
            risk_level = "Medium"
        else:
            risk_level = "High"

        return {
            'is_fraud': bool(prediction),
            'fraud_probability': float(probability),
            'risk_level': risk_level,
            'recommendation': self._get_recommendation(prediction, probability)
        }

    def _get_recommendation(self, prediction, probability):
        """Get recommendation based on prediction."""
        if prediction == 1:
            return "BLOCK - High risk of fraud detected"
        elif probability > 0.3:
            return "REVIEW - Manual review recommended"
        else:
            return "APPROVE - Low fraud risk"

def example_usage():
    """Example of how to use the fraud detection system."""
    # Initialize system
    fraud_detector = FraudDetectionSystem()

    # Example transaction
    sample_transaction = {
        'amount': 250.00,
        'category': 'Electronics',
        'payment_method': 'Credit_Card',
        'shipping_speed': 'Express',
        'device_type': 'Mobile',
        'hour': 2,
        'day_of_week': 1,
        'seller_reputation_score': 0.3,
        'seller_account_age_days': 30,
        'customer_account_age_days': 15,
        'previous_orders_count': 1,
        'location_match': 0,
        'velocity_1h': 5,
        'velocity_24h': 20,
        'payment_risk_score': 0.8,
        'device_risk_score': 0.7
    }

    # Make prediction
    result = fraud_detector.predict_fraud(sample_transaction)

    print("Fraud Detection Result:")
    print(f"Is Fraud: {result['is_fraud']}")
    print(f"Fraud Probability: {result['fraud_probability']:.3f}")
    print(f"Risk Level: {result['risk_level']}")
    print(f"Recommendation: {result['recommendation']}")

if __name__ == "__main__":
    example_usage()
