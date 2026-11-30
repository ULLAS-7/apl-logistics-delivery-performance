"""
Bespoke Visualizations Module for APL Logistics Global Supply Chain Platform.
Graphic Design Direction: Maritime Freight Intelligence & Telemetry Console.
Supports dynamic Light and Dark theme modes with zero-collision responsive layouts.
"""

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

FONT_FAMILY = "Plus Jakarta Sans, -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif"

def get_theme_colors(is_dark=False):
    """
    Returns palette corresponding to Light or Dark interface mode.
    """
    if is_dark:
        return {
            'bg': '#0F172A',
            'card': '#1E293B',
            'text_primary': '#F8FAFC',
            'text_secondary': '#94A3B8',
            'border': '#334155',
            'grid': '#334155',
            'navy_primary': '#38BDF8',   # Sky Blue for high visibility on dark
            'blue_secondary': '#818CF8', # Indigo light
            'alert_crimson': '#F87171',  # Soft Coral Red
            'alert_amber': '#FBBF24',    # Amber
            'signal_emerald': '#34D399', # Mint Green
            'map_ocean': '#0A1120',
            'map_land': '#1E293B',
            'map_coast': '#475569'
        }
    else:
        return {
            'bg': '#F8FAFC',
            'card': '#FFFFFF',
            'text_primary': '#0A192F',
            'text_secondary': '#475569',
            'border': '#E2E8F0',
            'grid': '#E2E8F0',
            'navy_primary': '#1E3A8A',   # Deep Navy
            'blue_secondary': '#2563EB', # Royal Blue
            'alert_crimson': '#DC2626',  # Deep Crimson
            'alert_amber': '#D97706',    # Deep Amber
            'signal_emerald': '#059669', # Emerald
            'map_ocean': '#E0F2FE',
            'map_land': '#F1F5F9',
            'map_coast': '#CBD5E1'
        }

def apply_chart_style(fig, title="", height=360, is_dark=False, show_legend=True):
    """
    Applies unified human-designed graphic styling to all Plotly figures.
    Guarantees that titles, legends, and axes never collide on any zoom level.
    """
    palette = get_theme_colors(is_dark)

    fig.update_layout(
        title={
            'text': title,
            'font': {'family': FONT_FAMILY, 'size': 13, 'color': palette['text_primary']},
            'x': 0.01,
            'xanchor': 'left',
            'y': 0.96,
            'yanchor': 'top'
        },
        font={'family': FONT_FAMILY, 'color': palette['text_secondary'], 'size': 11},
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=height,
        # Ample top and bottom margins prevent title and legend collisions
        margin=dict(l=20, r=20, t=55, b=65 if show_legend else 35),
        xaxis=dict(
            showgrid=True,
            gridcolor=palette['grid'],
            gridwidth=1,
            linecolor=palette['border'],
            tickfont=dict(size=10, family=FONT_FAMILY, color=palette['text_secondary'])
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor=palette['grid'],
            gridwidth=1,
            linecolor=palette['border'],
            tickfont=dict(size=10, family=FONT_FAMILY, color=palette['text_secondary'])
        ),
        legend=dict(
            font=dict(size=10, family=FONT_FAMILY, color=palette['text_secondary']),
            orientation="h",
            yanchor="top",
            y=-0.22, # Positioned cleanly below the chart area so it NEVER overlaps title
            xanchor="center",
            x=0.5
        )
    )
    return fig

def plot_kpi_gauge(value, title="On-Time Delivery Rate (%)", target=85.0, is_dark=False):
    """
    Precision angular dial displaying on-time compliance relative to SLA contract.
    """
    palette = get_theme_colors(is_dark)

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={'suffix': "%", 'font': {'size': 32, 'family': FONT_FAMILY, 'color': palette['text_primary']}},
        title={'text': title, 'font': {'size': 12, 'family': FONT_FAMILY, 'color': palette['text_secondary']}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': palette['border'], 'tickfont': {'size': 9, 'color': palette['text_secondary']}},
            'bar': {'color': palette['navy_primary'], 'thickness': 0.28},
            'bgcolor': palette['card'],
            'borderwidth': 0,
            'steps': [
                {'range': [0, 50], 'color': '#7F1D1D' if is_dark else '#FEE2E2'},
                {'range': [50, 75], 'color': '#78350F' if is_dark else '#FEF3C7'},
                {'range': [75, 100], 'color': '#064E3B' if is_dark else '#ECFDF5'}
            ],
            'threshold': {
                'line': {'color': palette['alert_crimson'], 'width': 3},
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

def plot_delivery_classification_pie(df, is_dark=False):
    """
    Donut chart of fulfillment taxonomy with editorial styling.
    """
    palette = get_theme_colors(is_dark)
    counts = df['Delivery_Classification'].value_counts().reset_index()
    counts.columns = ['Classification', 'Count']
    color_map = {
        'Delayed': palette['alert_crimson'],
        'On-time': palette['signal_emerald'],
        'Early': palette['navy_primary']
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
        marker=dict(line=dict(color=palette['card'], width=2))
    )
    fig.update_layout(
        title={
            'text': "Fulfillment Disposition Breakdown",
            'font': {'family': FONT_FAMILY, 'size': 13, 'color': palette['text_primary']},
            'x': 0.01,
            'y': 0.96
        },
        height=320,
        margin=dict(l=10, r=10, t=45, b=10),
        paper_bgcolor='rgba(0,0,0,0)',
        showlegend=False
    )
    return fig

def plot_delay_gap_histogram(df, is_dark=False):
    """
    Histogram of Delivery Delay Gap with SLA zero-line indicator.
    """
    palette = get_theme_colors(is_dark)
    fig = px.histogram(
        df,
        x='Delivery_Delay_Gap',
        nbins=25,
        color='Delivery_Classification',
        color_discrete_map={
            'Delayed': palette['alert_crimson'],
            'On-time': palette['signal_emerald'],
            'Early': palette['navy_primary']
        },
        labels={'Delivery_Delay_Gap': 'Delay Gap (Days)', 'count': 'Shipment Volume'}
    )
    fig.add_vline(
        x=0,
        line_dash="dot",
        line_color=palette['text_primary'],
        line_width=2,
        annotation_text="Contract SLA (0 Gap)",
        annotation_position="top right",
        annotation_font=dict(size=10, family=FONT_FAMILY, color=palette['text_primary'])
    )
    apply_chart_style(fig, title="Empirical Distribution of Delivery Delay Gap (Days)", height=320, is_dark=is_dark, show_legend=True)
    fig.update_layout(barmode='stack')
    return fig

def plot_shipping_mode_comparison(mode_df, is_dark=False):
    """
    Dual metric bar chart comparing scheduled compliance vs delay risk by carrier mode.
    Legend is positioned cleanly below to eliminate title overlap at any zoom level.
    """
    palette = get_theme_colors(is_dark)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=mode_df['Shipping Mode'],
        y=mode_df['on_time_rate'],
        name='On-Time Fulfillment (%)',
        marker_color=palette['navy_primary'],
        text=mode_df['on_time_rate'].apply(lambda x: f"{x:.1f}%"),
        textposition='auto',
        textfont=dict(family=FONT_FAMILY, size=10, color='white')
    ))
    fig.add_trace(go.Bar(
        x=mode_df['Shipping Mode'],
        y=mode_df['late_risk_ratio'] * 100.0,
        name='Late Delivery Risk (%)',
        marker_color=palette['alert_crimson'],
        text=(mode_df['late_risk_ratio'] * 100.0).apply(lambda x: f"{x:.1f}%"),
        textposition='auto',
        textfont=dict(family=FONT_FAMILY, size=10, color='white')
    ))
    apply_chart_style(fig, title="Modal Velocity: On-Time Fulfillment vs Late Risk Ratio", height=340, is_dark=is_dark, show_legend=True)
    fig.update_layout(
        barmode='group',
        yaxis=dict(title="Percentage (%)", range=[0, 115])
    )
    return fig

def plot_regional_heatmap(reg_df, is_dark=False):
    """
    Heatmap of Regional Delay Index across continental markets.
    """
    palette = get_theme_colors(is_dark)
    pivot = reg_df.pivot(index='Order Region', columns='Market', values='regional_delay_index').fillna(0)
    fig = px.imshow(
        pivot,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale=[
            [0.0, palette['signal_emerald']],
            [0.5, palette['alert_amber']],
            [1.0, palette['alert_crimson']]
        ],
        labels=dict(color="RDI Index")
    )
    fig.update_traces(
        textfont=dict(family=FONT_FAMILY, size=10, color=palette['text_primary'])
    )
    apply_chart_style(fig, title="Regional Delay Index (RDI) Matrix (Values > 1.0 = Elevated Delay)", height=440, is_dark=is_dark, show_legend=False)
    return fig

def plot_geographic_scatter(df_sample, is_dark=False):
    """
    Geospatial coordinate scatter plot highlighting shipment delay density.
    Fixed: Uses 'showlakes' property to eliminate Plotly schema error.
    """
    palette = get_theme_colors(is_dark)
    fig = px.scatter_geo(
        df_sample,
        lat='Latitude',
        lon='Longitude',
        color='Late_delivery_risk',
        color_continuous_scale=[palette['signal_emerald'], palette['alert_crimson']],
        hover_name='Order Country',
        hover_data={'Order Region': True, 'Market': True, 'Shipping Mode': True, 'Delivery_Delay_Gap': True, 'Latitude': False, 'Longitude': False},
        projection="natural earth"
    )
    fig.update_traces(marker=dict(size=4, opacity=0.75))
    fig.update_layout(
        title={
            'text': "Global Distribution Telemetry Hotspots (Red = Delayed Shipments)",
            'font': {'family': FONT_FAMILY, 'size': 13, 'color': palette['text_primary']},
            'x': 0.01,
            'y': 0.96
        },
        height=440,
        margin=dict(l=0, r=0, t=45, b=0),
        paper_bgcolor='rgba(0,0,0,0)',
        geo=dict(
            showland=True,
            landcolor=palette['map_land'],
            oceancolor=palette['map_ocean'],
            showocean=True,
            lakecolor=palette['map_ocean'],
            showlakes=True, # FIXED: Correct property name is showlakes
            coastlinecolor=palette['map_coast'],
            countrycolor=palette['map_coast']
        ),
        coloraxis_showscale=False
    )
    return fig

def plot_customer_segment_exposure(seg_df, is_dark=False):
    """
    Horizontal bar chart showing financial exposure ($ USD) by customer tier.
    """
    palette = get_theme_colors(is_dark)
    fig = px.bar(
        seg_df,
        y='Customer Segment',
        x='delayed_sales_exposure',
        orientation='h',
        text=seg_df['delayed_sales_exposure'].apply(lambda x: f"${x/1e6:.2f}M USD"),
        color='Customer Segment',
        color_discrete_sequence=[palette['navy_primary'], palette['blue_secondary'], palette['signal_emerald']]
    )
    apply_chart_style(fig, title="Delayed Freight Financial Value Exposed to SLA Penalty ($ USD)", height=260, is_dark=is_dark, show_legend=False)
    fig.update_layout(
        showlegend=False,
        xaxis=dict(title="Delayed Sales ($ USD)", showgrid=True),
        yaxis=dict(title="")
    )
    return fig
