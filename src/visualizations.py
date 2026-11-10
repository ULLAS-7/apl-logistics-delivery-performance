"""
Bespoke Visualizations Module for APL Logistics Global Supply Chain Platform.
Graphic Design Direction: Maritime Freight Intelligence & Telemetry Console.
Palette: Deep Naval Blue, Signal Slate, Crimson Alert, Forest Emerald, Maritime Amber.
"""

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

# Professional Maritime Freight Palette
MARITIME_COLORS = {
    'navy_dark': '#0A192F',
    'navy_primary': '#1E3A8A',
    'blue_secondary': '#2563EB',
    'slate_border': '#E2E8F0',
    'slate_text': '#334155',
    'alert_crimson': '#DC2626',
    'alert_amber': '#D97706',
    'signal_emerald': '#059669',
    'surface_card': '#FFFFFF',
    'surface_bg': '#F8FAFC'
}

FONT_FAMILY = "Plus Jakarta Sans, -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif"

def apply_chart_style(fig, title="", height=360):
    """
    Applies unified human-designed graphic styling to all Plotly figures.
    """
    fig.update_layout(
        title={
            'text': title,
            'font': {'family': FONT_FAMILY, 'size': 14, 'color': MARITIME_COLORS['navy_dark']},
            'x': 0.01,
            'xanchor': 'left'
        },
        font={'family': FONT_FAMILY, 'color': MARITIME_COLORS['slate_text'], 'size': 11},
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=height,
        margin=dict(l=15, r=15, t=45, b=25),
        xaxis=dict(
            showgrid=True,
            gridcolor='#E2E8F0',
            gridwidth=1,
            linecolor='#CBD5E1',
            tickfont=dict(size=10, family=FONT_FAMILY)
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor='#E2E8F0',
            gridwidth=1,
            linecolor='#CBD5E1',
            tickfont=dict(size=10, family=FONT_FAMILY)
        ),
        legend=dict(
            font=dict(size=10, family=FONT_FAMILY),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    return fig

def plot_kpi_gauge(value, title="On-Time Delivery Rate (%)", target=85.0):
    """
    Precision angular dial displaying on-time compliance relative to SLA contract.
    """
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={'suffix': "%", 'font': {'size': 32, 'family': FONT_FAMILY, 'color': MARITIME_COLORS['navy_dark']}},
        title={'text': title, 'font': {'size': 13, 'family': FONT_FAMILY, 'color': '#64748B'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#94A3B8", 'tickfont': {'size': 9}},
            'bar': {'color': MARITIME_COLORS['navy_primary'], 'thickness': 0.28},
            'bgcolor': "#F1F5F9",
            'borderwidth': 0,
            'steps': [
                {'range': [0, 50], 'color': '#FEE2E2'},
                {'range': [50, 75], 'color': '#FEF3C7'},
                {'range': [75, 100], 'color': '#ECFDF5'}
            ],
            'threshold': {
                'line': {'color': MARITIME_COLORS['alert_crimson'], 'width': 3},
                'thickness': 0.8,
                'value': target
            }
        }
    ))
    fig.update_layout(
        height=230,
        margin=dict(l=20, r=20, t=30, b=10),
        paper_bgcolor='rgba(0,0,0,0)'
    )
    return fig

def plot_delivery_classification_pie(df):
    """
    Donut chart of fulfillment taxonomy with editorial styling.
    """
    counts = df['Delivery_Classification'].value_counts().reset_index()
    counts.columns = ['Classification', 'Count']
    color_map = {
        'Delayed': MARITIME_COLORS['alert_crimson'],
        'On-time': MARITIME_COLORS['signal_emerald'],
        'Early': MARITIME_COLORS['blue_secondary']
    }
    fig = px.pie(
        counts,
        names='Classification',
        values='Count',
        hole=0.55,
        color='Classification',
        color_discrete_map=color_map
    )
    fig.update_traces(
        textposition='inside',
        textinfo='percent+label',
        insidetextfont=dict(family=FONT_FAMILY, size=11, color='white'),
        marker=dict(line=dict(color='#FFFFFF', width=2))
    )
    fig.update_layout(
        title={
            'text': "Fulfillment Disposition Breakdown",
            'font': {'family': FONT_FAMILY, 'size': 14, 'color': MARITIME_COLORS['navy_dark']}
        },
        height=320,
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor='rgba(0,0,0,0)',
        showlegend=False
    )
    return fig

def plot_delay_gap_histogram(df):
    """
    Histogram of Delivery Delay Gap with SLA zero-line indicator.
    """
    fig = px.histogram(
        df,
        x='Delivery_Delay_Gap',
        nbins=25,
        color='Delivery_Classification',
        color_discrete_map={
            'Delayed': MARITIME_COLORS['alert_crimson'],
            'On-time': MARITIME_COLORS['signal_emerald'],
            'Early': MARITIME_COLORS['blue_secondary']
        },
        labels={'Delivery_Delay_Gap': 'Delay Gap in Days (Actual - Scheduled)', 'count': 'Shipment Volume'}
    )
    fig.add_vline(
        x=0,
        line_dash="dot",
        line_color=MARITIME_COLORS['navy_dark'],
        line_width=2,
        annotation_text="Contract SLA (0 Gap)",
        annotation_position="top right",
        annotation_font=dict(size=10, family=FONT_FAMILY, color=MARITIME_COLORS['navy_dark'])
    )
    apply_chart_style(fig, title="Empirical Distribution of Delivery Delay Gap (Days)", height=320)
    fig.update_layout(barmode='stack')
    return fig

def plot_shipping_mode_comparison(mode_df):
    """
    Dual metric bar chart comparing scheduled compliance vs delay risk by carrier mode.
    """
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=mode_df['Shipping Mode'],
        y=mode_df['on_time_rate'],
        name='On-Time Fulfillment (%)',
        marker_color=MARITIME_COLORS['navy_primary'],
        text=mode_df['on_time_rate'].apply(lambda x: f"{x:.1f}%"),
        textposition='auto',
        textfont=dict(family=FONT_FAMILY, size=10, color='white')
    ))
    fig.add_trace(go.Bar(
        x=mode_df['Shipping Mode'],
        y=mode_df['late_risk_ratio'] * 100.0,
        name='Late Delivery Risk (%)',
        marker_color=MARITIME_COLORS['alert_crimson'],
        text=(mode_df['late_risk_ratio'] * 100.0).apply(lambda x: f"{x:.1f}%"),
        textposition='auto',
        textfont=dict(family=FONT_FAMILY, size=10, color='white')
    ))
    apply_chart_style(fig, title="Modal Velocity Comparison: On-Time Fulfillment vs Late Risk Ratio", height=340)
    fig.update_layout(
        barmode='group',
        yaxis=dict(title="Percentage (%)", range=[0, 115])
    )
    return fig

def plot_regional_heatmap(reg_df):
    """
    Heatmap of Regional Delay Index across continental markets.
    """
    pivot = reg_df.pivot(index='Order Region', columns='Market', values='regional_delay_index').fillna(0)
    fig = px.imshow(
        pivot,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale=[
            [0.0, "#059669"],   # Green for low risk
            [0.5, "#FDE68A"],   # Amber for neutral
            [1.0, "#DC2626"]    # Red for high risk
        ],
        labels=dict(color="RDI Index")
    )
    fig.update_traces(
        textfont=dict(family=FONT_FAMILY, size=10)
    )
    apply_chart_style(fig, title="Regional Delay Index (RDI) Matrix | Values > 1.0 Indicate Corridors with Chronic Delays", height=440)
    return fig

def plot_geographic_scatter(df_sample):
    """
    Geospatial coordinate scatter plot highlighting shipment delay density.
    """
    fig = px.scatter_geo(
        df_sample,
        lat='Latitude',
        lon='Longitude',
        color='Late_delivery_risk',
        color_continuous_scale=[MARITIME_COLORS['signal_emerald'], MARITIME_COLORS['alert_crimson']],
        hover_name='Order Country',
        hover_data={'Order Region': True, 'Market': True, 'Shipping Mode': True, 'Delivery_Delay_Gap': True, 'Latitude': False, 'Longitude': False},
        projection="natural earth"
    )
    fig.update_traces(marker=dict(size=4, opacity=0.75))
    fig.update_layout(
        title={
            'text': "Global Distribution Telemetry Hotspots (Red = Delayed Shipments)",
            'font': {'family': FONT_FAMILY, 'size': 14, 'color': MARITIME_COLORS['navy_dark']}
        },
        height=440,
        margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor='rgba(0,0,0,0)',
        geo=dict(
            showland=True,
            landcolor='#F1F5F9',
            oceancolor='#E0F2FE',
            showocean=True,
            lakecolor='#E0F2FE',
            showlake=True,
            coastlinecolor='#CBD5E1',
            countrycolor='#CBD5E1'
        ),
        coloraxis_showscale=False
    )
    return fig

def plot_customer_segment_exposure(seg_df):
    """
    Horizontal bar chart showing financial exposure ($ USD) by customer tier.
    """
    fig = px.bar(
        seg_df,
        y='Customer Segment',
        x='delayed_sales_exposure',
        orientation='h',
        text=seg_df['delayed_sales_exposure'].apply(lambda x: f"${x/1e6:.2f}M USD"),
        color='Customer Segment',
        color_discrete_sequence=[MARITIME_COLORS['navy_primary'], MARITIME_COLORS['blue_secondary'], '#0D9488']
    )
    apply_chart_style(fig, title="Delayed Freight Financial Value Exposed to SLA Penalty ($ USD)", height=260)
    fig.update_layout(
        showlegend=False,
        xaxis=dict(title="Delayed Sales ($ USD)", showgrid=True),
        yaxis=dict(title="")
    )
    return fig
