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
    Automatically retrieves dataset if missing.
    """
    if filepath is None:
        potential_paths = [
            os.path.join(os.path.dirname(__file__), '..', 'data', 'project1_dataset.csv'),
            os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'project1_dataset.csv'),
            os.path.join('data', 'project1_dataset.csv'),
            'project1_dataset.csv'
        ]
        for p in potential_paths:
            if os.path.exists(p):
                filepath = p
                break
    
    if filepath is None or not os.path.exists(filepath):
        target_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
        os.makedirs(target_dir, exist_ok=True)
        download_target = os.path.join(target_dir, 'project1_dataset.csv')
        url = 'https://drive.google.com/uc?id=1RyHvfQcwuT-mIA_UVRJtNnPIpN07oKZ-'
        try:
            import gdown
            gdown.download(url, download_target, quiet=False)
            filepath = download_target
        except Exception as e:
            raise FileNotFoundError(f"Could not locate or download project1_dataset.csv: {e}")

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
    df = df[df['Days for shipping (real)'] >= 0].copy()
    df = df[df['Days for shipment (scheduled)'] >= 0].copy()

    # 3. Delivery Gap Calculation
    df['Delivery_Delay_Gap'] = df['Days for shipping (real)'] - df['Days for shipment (scheduled)']

    # 4. Delivery Classification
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
