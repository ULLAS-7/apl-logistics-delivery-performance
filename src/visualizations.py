"""
Interactive Visualizations Module for Project 1:
Delivery Performance, Delay Risk, and Logistics Efficiency Analysis in Global Supply Chain Operations.
"""

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

COLOR_PALETTE = {
    'primary': '#1E3A8A',     # Dark Blue
    'secondary': '#3B82F6',   # Light Blue
    'accent': '#F59E0B',      # Amber
    'danger': '#EF4444',      # Red
    'success': '#10B981',     # Emerald
    'dark': '#1F2937',        # Gray dark
    'light': '#F3F4F6'        # Gray light
}

def plot_kpi_gauge(value, title="On-Time Delivery Rate (%)", target=85.0):
    """
    Renders an interactive KPI gauge chart.
    """
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 18, 'color': '#111827'}},
        delta={'reference': target, 'increasing': {'color': "#10B981"}, 'decreasing': {'color': "#EF4444"}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': COLOR_PALETTE['primary']},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 50], 'color': '#FEE2E2'},
                {'range': [50, 75], 'color': '#FEF3C7'},
                {'range': [75, 100], 'color': '#D1FAE5'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': target
            }
        }
    ))
    fig.update_layout(height=260, margin=dict(l=20, r=20, t=40, b=20))
    return fig

def plot_delivery_classification_pie(df):
    """
    Donut chart of Delivery Classification (Delayed vs On-time vs Early)
    """
    counts = df['Delivery_Classification'].value_counts().reset_index()
    counts.columns = ['Classification', 'Count']
    color_map = {
        'Delayed': COLOR_PALETTE['danger'],
        'On-time': COLOR_PALETTE['success'],
        'Early': COLOR_PALETTE['secondary']
    }
    fig = px.pie(
        counts,
        names='Classification',
        values='Count',
        title="Delivery Fulfillment Distribution",
        hole=0.45,
        color='Classification',
        color_discrete_map=color_map
    )
    fig.update_traces(textposition='inside', textinfo='percent+label')
    fig.update_layout(height=320, margin=dict(l=20, r=20, t=40, b=20))
    return fig

def plot_delay_gap_histogram(df):
    """
    Histogram of Delivery Delay Gap with distribution styling.
    """
    fig = px.histogram(
        df,
        x='Delivery_Delay_Gap',
        nbins=25,
        title="Distribution of Delivery Delay Gap (Days for shipping real - scheduled)",
        color='Delivery_Classification',
        color_discrete_map={
            'Delayed': COLOR_PALETTE['danger'],
            'On-time': COLOR_PALETTE['success'],
            'Early': COLOR_PALETTE['secondary']
        },
        labels={'Delivery_Delay_Gap': 'Delay Gap (Days)', 'count': 'Number of Orders'}
    )
    fig.add_vline(x=0, line_dash="dash", line_color="#111827", annotation_text="Target (0 Gap)")
    fig.update_layout(height=340, margin=dict(l=20, r=20, t=40, b=20), barmode='overlay')
    return fig

def plot_shipping_mode_comparison(mode_df):
    """
    Bar chart comparing Delay Gap and On-Time Rate across shipping modes.
    """
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=mode_df['Shipping Mode'],
        y=mode_df['on_time_rate'],
        name='On-Time Rate (%)',
        marker_color=COLOR_PALETTE['primary'],
        text=mode_df['on_time_rate'].apply(lambda x: f"{x:.1f}%"),
        textposition='auto'
    ))
    fig.add_trace(go.Bar(
        x=mode_df['Shipping Mode'],
        y=mode_df['late_risk_ratio'] * 100.0,
        name='Late Risk Ratio (%)',
        marker_color=COLOR_PALETTE['danger'],
        text=(mode_df['late_risk_ratio'] * 100.0).apply(lambda x: f"{x:.1f}%"),
        textposition='auto'
    ))
    fig.update_layout(
        title="Shipping Mode SLA Compliance & Delay Risk Comparison",
        barmode='group',
        yaxis=dict(title="Percentage (%)", range=[0, 110]),
        height=350,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig

def plot_regional_heatmap(reg_df):
    """
    Heatmap of Regional Delay Index by Market and Order Region.
    """
    pivot = reg_df.pivot(index='Order Region', columns='Market', values='regional_delay_index').fillna(0)
    fig = px.imshow(
        pivot,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdYlGn_r",
        title="Regional Delay Risk Index Heatmap (Values > 1.0 indicate elevated delay risk)",
        labels=dict(color="Delay Index")
    )
    fig.update_layout(height=450, margin=dict(l=20, r=20, t=40, b=20))
    return fig

def plot_geographic_scatter(df_sample):
    """
    Geographic scatter visualization using Latitude and Longitude coordinates.
    """
    fig = px.scatter_geo(
        df_sample,
        lat='Latitude',
        lon='Longitude',
        color='Late_delivery_risk',
        color_continuous_scale=['#10B981', '#EF4444'],
        hover_name='Order Country',
        hover_data=['Order Region', 'Market', 'Shipping Mode', 'Delivery_Delay_Gap'],
        title="Global Shipment Geographic Delay Hotspots (Red = High Delay Risk)",
        projection="natural earth"
    )
    fig.update_layout(height=480, margin=dict(l=10, r=10, t=40, b=10))
    return fig

def plot_customer_segment_exposure(seg_df):
    """
    Financial exposure of delayed deliveries by Customer Segment.
    """
    fig = px.bar(
        seg_df,
        x='Customer Segment',
        y='delayed_sales_exposure',
        color='Customer Segment',
        text_auto='.2s',
        title="Delayed Sales Financial Exposure by Customer Segment ($ USD)",
        labels={'delayed_sales_exposure': 'Delayed Sales Exposure ($ USD)'},
        color_discrete_sequence=['#1E3A8A', '#3B82F6', '#10B981']
    )
    fig.update_layout(height=340, margin=dict(l=20, r=20, t=40, b=20), showlegend=False)
    return fig
