"""
Data Loading and Validation Module for Project 1:
Delivery Performance, Delay Risk, and Logistics Efficiency Analysis in Global Supply Chain Operations.
"""

import pandas as pd
import numpy as np
import os

def load_and_preprocess_data(filepath=None):
    """
    Load and clean supply chain dataset.
    Computes Delivery Delay Gap and Delivery Classification.
    """
    if filepath is None:
        # Search common paths
        potential_paths = [
            os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'project1_dataset.csv'),
            os.path.join('data', 'project1_dataset.csv'),
            'project1_dataset.csv'
        ]
        for p in potential_paths:
            if os.path.exists(p):
                filepath = p
                break
    
    if filepath is None or not os.path.exists(filepath):
        raise FileNotFoundError(f"Could not locate project1_dataset.csv at {filepath}")

    try:
        df = pd.read_csv(filepath, encoding='utf-8')
    except UnicodeDecodeError:
        df = pd.read_csv(filepath, encoding='ISO-8859-1')
    
    # 1. Handle missing values
    if 'Customer Lname' in df.columns:
        df['Customer Lname'] = df['Customer Lname'].fillna('Unknown')
    if 'Customer Zipcode' in df.columns:
        df['Customer Zipcode'] = df['Customer Zipcode'].fillna(0).astype(int)

    # 2. Shipping Duration Validation
    # Filter negative or absurd duration if present
    df = df[df['Days for shipping (real)'] >= 0].copy()
    df = df[df['Days for shipment (scheduled)'] >= 0].copy()

    # 3. Delivery Gap Calculation
    # Delay Gap = Days for shipping (real) - Days for shipment (scheduled)
    df['Delivery_Delay_Gap'] = df['Days for shipping (real)'] - df['Days for shipment (scheduled)']

    # 4. Delivery Classification
    # On-time, Delayed, Early
    conditions = [
        df['Delivery_Delay_Gap'] > 0,
        df['Delivery_Delay_Gap'] == 0,
        df['Delivery_Delay_Gap'] < 0
    ]
    choices = ['Delayed', 'On-time', 'Early']
    df['Delivery_Classification'] = np.select(conditions, choices, default='On-time')

    # Standardize string fields
    if 'Market' in df.columns:
        df['Market'] = df['Market'].astype(str).str.strip()
    if 'Order Region' in df.columns:
        df['Order Region'] = df['Order Region'].astype(str).str.strip()
    if 'Shipping Mode' in df.columns:
        df['Shipping Mode'] = df['Shipping Mode'].astype(str).str.strip()
    if 'Customer Segment' in df.columns:
        df['Customer Segment'] = df['Customer Segment'].astype(str).str.strip()

    return df

