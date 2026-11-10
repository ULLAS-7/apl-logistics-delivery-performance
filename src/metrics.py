"""
KPI and Metric Engine for Project 1:
Delivery Performance, Delay Risk, and Logistics Efficiency Analysis in Global Supply Chain Operations.
"""

import pandas as pd
import numpy as np

def calculate_kpis(df):
    """
    Computes core logistics Key Performance Indicators (KPIs)
    """
    total_orders = len(df)
    if total_orders == 0:
        return {
            'total_orders': 0,
            'on_time_delivery_rate': 0.0,
            'avg_delivery_delay': 0.0,
            'late_delivery_risk_ratio': 0.0,
            'delayed_orders_count': 0,
            'on_time_orders_count': 0,
            'early_orders_count': 0,
            'total_sales': 0.0,
            'total_profit': 0.0
        }

    # On-Time Delivery Rate (%) = % of orders delivered within or before scheduled time
    # (On-time + Early) / Total * 100
    on_time_or_early = df[df['Delivery_Delay_Gap'] <= 0]
    on_time_delivery_rate = (len(on_time_or_early) / total_orders) * 100.0

    # Average Delivery Delay (Days)
    avg_delivery_delay = df['Delivery_Delay_Gap'].mean()

    # Late Delivery Risk Ratio (%)
    late_delivery_risk_ratio = df['Late_delivery_risk'].mean() * 100.0

    # Counts
    delayed_count = (df['Delivery_Classification'] == 'Delayed').sum()
    on_time_count = (df['Delivery_Classification'] == 'On-time').sum()
    early_count = (df['Delivery_Classification'] == 'Early').sum()

    total_sales = df['Sales'].sum() if 'Sales' in df.columns else 0.0
    total_profit = df['Order Profit Per Order'].sum() if 'Order Profit Per Order' in df.columns else 0.0

    return {
        'total_orders': total_orders,
        'on_time_delivery_rate': on_time_delivery_rate,
        'avg_delivery_delay': avg_delivery_delay,
        'late_delivery_risk_ratio': late_delivery_risk_ratio,
        'delayed_orders_count': int(delayed_count),
        'on_time_orders_count': int(on_time_count),
        'early_orders_count': int(early_count),
        'total_sales': total_sales,
        'total_profit': total_profit
    }

def shipping_mode_efficiency_index(df):
    """
    Calculates Shipping Mode Efficiency Index (SMEI).
    SMEI = (1 - Delay Rate) * (Scheduled Days / Actual Days)
    Higher index indicates higher adherence and operational speed.
    """
    grouped = df.groupby('Shipping Mode').agg(
        total_orders=('Delivery_Delay_Gap', 'count'),
        delayed_orders=('Delivery_Delay_Gap', lambda x: (x > 0).sum()),
        avg_delay_gap=('Delivery_Delay_Gap', 'mean'),
        avg_real_days=('Days for shipping (real)', 'mean'),
        avg_sched_days=('Days for shipment (scheduled)', 'mean'),
        late_risk_ratio=('Late_delivery_risk', 'mean')
    ).reset_index()

    grouped['on_time_rate'] = (1 - (grouped['delayed_orders'] / grouped['total_orders'])) * 100.0
    grouped['schedule_adherence_ratio'] = grouped['avg_sched_days'] / np.maximum(grouped['avg_real_days'], 0.1)
    grouped['efficiency_index'] = (grouped['on_time_rate'] / 100.0) * grouped['schedule_adherence_ratio'] * 100.0
    
    return grouped.sort_values(by='efficiency_index', ascending=False)

def regional_delay_index(df):
    """
    Calculates Regional Delay Index (RDI) for markets and regions.
    RDI = (Region Avg Delay / Global Avg Delay) * (Region Delay Risk / Global Delay Risk)
    Values > 1.0 indicate disproportionate delay risk.
    """
    global_avg_delay = max(df['Delivery_Delay_Gap'].mean(), 0.01)
    global_late_risk = max(df['Late_delivery_risk'].mean(), 0.01)

    reg = df.groupby(['Market', 'Order Region']).agg(
        total_orders=('Delivery_Delay_Gap', 'count'),
        avg_delay=('Delivery_Delay_Gap', 'mean'),
        late_risk=('Late_delivery_risk', 'mean'),
        total_sales=('Sales', 'sum'),
        total_profit=('Order Profit Per Order', 'sum')
    ).reset_index()

    reg['regional_delay_index'] = (reg['avg_delay'] / global_avg_delay) * (reg['late_risk'] / global_late_risk)
    reg['risk_status'] = np.where(reg['regional_delay_index'] > 1.1, 'High Risk',
                          np.where(reg['regional_delay_index'] < 0.9, 'Low Risk', 'Moderate Risk'))

    return reg.sort_values(by='regional_delay_index', ascending=False)

def customer_segment_impact(df):
    """
    Analyzes delay impact and SLA risk exposure across Customer Segments.
    """
    seg = df.groupby('Customer Segment').agg(
        total_orders=('Delivery_Delay_Gap', 'count'),
        delayed_orders=('Delivery_Delay_Gap', lambda x: (x > 0).sum()),
        avg_delay=('Delivery_Delay_Gap', 'mean'),
        late_risk_pct=('Late_delivery_risk', lambda x: x.mean() * 100.0),
        total_sales=('Sales', 'sum'),
        total_profit=('Order Profit Per Order', 'sum')
    ).reset_index()

    seg['on_time_rate'] = (1 - (seg['delayed_orders'] / seg['total_orders'])) * 100.0
    seg['delayed_sales_exposure'] = seg['total_sales'] * (seg['delayed_orders'] / seg['total_orders'])

    return seg

