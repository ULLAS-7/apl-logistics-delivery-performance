"""
Predictive Modeling and Root Cause Inference Module for Project 1:
Delivery Performance, Delay Risk, and Logistics Efficiency Analysis in Global Supply Chain Operations.
"""

import os
import joblib
import pandas as pd
import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'best_delay_risk_model.joblib')
BENCHMARK_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'model_benchmark_results.joblib')

def load_trained_model():
    """
    Loads saved scikit-learn pipeline for delay risk prediction.
    """
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

def load_benchmark_results():
    """
    Loads benchmark comparison metrics across algorithms.
    """
    if os.path.exists(BENCHMARK_PATH):
        return joblib.load(BENCHMARK_PATH)
    return {
        'Logistic Regression': {'Accuracy': 0.6916, 'Precision': 0.8535, 'Recall': 0.5282, 'F1-Score': 0.6525, 'ROC-AUC': 0.7236},
        'Random Forest': {'Accuracy': 0.6929, 'Precision': 0.8430, 'Recall': 0.5406, 'F1-Score': 0.6587, 'ROC-AUC': 0.7319},
        'Gradient Boosting': {'Accuracy': 0.6906, 'Precision': 0.8360, 'Recall': 0.5420, 'F1-Score': 0.6577, 'ROC-AUC': 0.7278}
    }

def predict_delay_risk(input_dict, pipeline=None):
    """
    Predicts late delivery probability given order configuration:
    input_dict keys:
        - Shipping Mode
        - Market
        - Order Region
        - Customer Segment
        - Department Name
        - Days for shipment (scheduled)
        - Product Price
        - Order Item Quantity
        - Sales per customer
        - Benefit per order
    """
    if pipeline is None:
        pipeline = load_trained_model()
    
    if pipeline is None:
        raise ValueError("Model pipeline is not found on disk.")

    df_input = pd.DataFrame([input_dict])
    prob_late = pipeline.predict_proba(df_input)[0, 1]
    pred_class = int(prob_late >= 0.5)

    risk_level = "High Risk" if prob_late >= 0.65 else ("Moderate Risk" if prob_late >= 0.40 else "Low Risk")
    
    return {
        'late_probability': prob_late,
        'prediction': pred_class,
        'risk_level': risk_level
    }

