"""
APL Logistics | Global Fleet Telemetry & Delay Risk Platform
Enterprise Dispatch & Supply Chain Diagnostic Platform
Developed for Unified Mentor Data Science Internship
Includes Dynamic Light & Dark Theme Modes and Responsive Collision-Free Layouts.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys

# Add src to path
sys.path.append(os.path.dirname(__file__))

from src.data_loader import load_and_preprocess_data
from src.metrics import calculate_kpis, shipping_mode_efficiency_index, regional_delay_index, customer_segment_impact
from src.visualizations import (
    plot_kpi_gauge,
    plot_delivery_classification_pie,
    plot_delay_gap_histogram,
    plot_shipping_mode_comparison,
    plot_regional_heatmap,
    plot_geographic_scatter,
    plot_customer_segment_exposure,
    get_theme_colors
)
from src.models import load_trained_model, load_benchmark_results, predict_delay_risk

# Page Configuration
st.set_page_config(
    page_title="APL Logistics | Global Fleet Telemetry Console",
    page_icon="⚓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------- SIDEBAR CONTROLS & THEME TOGGLE -----------------
st.sidebar.markdown("### OPERATIONAL PARAMETERS")
theme_choice = st.sidebar.radio(
    "Interface Theme",
    ["☀️ Light Mode", "🌙 Dark Mode"],
    index=0,
    horizontal=True,
    help="Toggle between high-contrast day and dark telemetry command mode."
)
is_dark = ("Dark" in theme_choice)

# Dynamic CSS for Light vs Dark Theme with responsive anti-collision layout
if is_dark:
    bg_color = "#0B0F19"
    card_bg = "#1E293B"
    text_color = "#F8FAFC"
    sub_color = "#94A3B8"
    border_color = "#334155"
    terminal_bg = "#070D18"
    tab_active_bg = "#38BDF8"
    tab_active_text = "#0B0F19"
    tag_bg = "#334155"
    tag_text = "#E2E8F0"
else:
    bg_color = "#F8FAFC"
    card_bg = "#FFFFFF"
    text_color = "#0F172A"
    sub_color = "#475569"
    border_color = "#E2E8F0"
    terminal_bg = "#0A192F"
    tab_active_bg = "#0A192F"
    tab_active_text = "#FFFFFF"
    tag_bg = "#F1F5F9"
    tag_text = "#334155"

st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap');

    html, body, [class*="css"], .stApp {{
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: {text_color} !important;
        background-color: {bg_color} !important;
    }}

    /* Top Terminal Branding Bar */
    .terminal-bar {{
        background: {terminal_bg};
        border-bottom: 2px solid #2563EB;
        padding: 16px 22px;
        border-radius: 6px;
        margin-bottom: 18px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
        min-width: 0;
    }}
    .terminal-brand {{
        color: #FFFFFF;
        font-weight: 800;
        font-size: 15px;
        letter-spacing: 1.2px;
        display: flex;
        align-items: center;
        gap: 10px;
        flex-wrap: wrap;
    }}
    .terminal-sub {{
        color: #94A3B8;
        font-size: 11px;
        letter-spacing: 0.8px;
        font-family: 'JetBrains Mono', monospace;
    }}
    .terminal-badge {{
        background: rgba(37, 99, 235, 0.25);
        border: 1px solid #3B82F6;
        color: #93C5FD;
        font-size: 10.5px;
        padding: 3px 8px;
        border-radius: 4px;
        font-family: 'JetBrains Mono', monospace;
        white-space: nowrap;
    }}

    /* KPI Readout Cards */
    .kpi-container {{
        background: {card_bg};
        border: 1px solid {border_color};
        border-radius: 6px;
        padding: 14px 18px;
        margin-bottom: 12px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        min-width: 0;
        overflow: hidden;
    }}
    .kpi-label {{
        font-size: 10.5px;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        color: {sub_color};
        font-weight: 600;
        margin-bottom: 4px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}
    .kpi-value {{
        font-size: 26px;
        font-weight: 800;
        color: {text_color};
        font-family: 'JetBrains Mono', monospace;
        letter-spacing: -0.5px;
        line-height: 1.1;
    }}
    .kpi-status-tag {{
        display: inline-block;
        font-size: 9.5px;
        font-weight: 700;
        padding: 2px 6px;
        border-radius: 3px;
        margin-top: 6px;
        font-family: 'JetBrains Mono', monospace;
        white-space: nowrap;
    }}
    .status-critical {{
        background: {'#450A0A' if is_dark else '#FEE2E2'};
        color: {'#FCA5A5' if is_dark else '#991B1B'};
    }}
    .status-nominal {{
        background: {'#064E3B' if is_dark else '#ECFDF5'};
        color: {'#6EE7B7' if is_dark else '#065F46'};
    }}
    .status-monitor {{
        background: {'#451A03' if is_dark else '#FEF3C7'};
        color: {'#FCD34D' if is_dark else '#92400E'};
    }}

    /* Tab Design */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 6px;
        border-bottom: 1px solid {border_color};
        padding-bottom: 4px;
        flex-wrap: wrap;
    }}
    .stTabs [data-baseweb="tab"] {{
        height: 40px;
        border-radius: 4px;
        padding: 0 14px;
        color: {sub_color} !important;
        font-weight: 600;
        font-size: 12.5px;
        letter-spacing: 0.2px;
        background: transparent;
        border: none;
    }}
    .stTabs [aria-selected="true"] {{
        background: {tab_active_bg} !important;
        color: {tab_active_text} !important;
    }}

    /* Executive Callout Card */
    .callout-box {{
        background: {card_bg};
        border: 1px solid {border_color};
        border-left: 3px solid #2563EB;
        padding: 16px 20px;
        border-radius: 4px;
        margin: 14px 0;
        min-width: 0;
    }}
    .callout-title {{
        font-size: 13px;
        font-weight: 700;
        color: {text_color};
        margin-bottom: 4px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }}
    .callout-body {{
        font-size: 12.5px;
        color: {sub_color};
        line-height: 1.55;
    }}
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def get_cached_dataset():
    return load_and_preprocess_data()

try:
    df_raw = get_cached_dataset()
except Exception as err:
    st.error(f"Dataset load failure: {err}")
    st.stop()

# ----------------- TOP TERMINAL HEADER -----------------
st.markdown("""
<div class="terminal-bar">
    <div>
        <div class="terminal-brand">
            APL LOGISTICS &nbsp;//&nbsp; KWE GROUP
            <span class="terminal-badge">FLEET TELEMETRY CONSOLE</span>
        </div>
        <div class="terminal-sub">GLOBAL SUPPLY CHAIN DIAGNOSTICS &amp; PRE-DISPATCH SLA RISK ENGINE</div>
    </div>
    <div style="display:flex; gap:10px; align-items:center; flex-wrap:wrap;">
        <span class="terminal-badge">SOURCE: 180,519 SHIPMENTS</span>
        <span class="terminal-badge">SLA TARGET: 85.0%</span>
        <span class="terminal-badge">ISO 28000 SPEC</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ----------------- SIDEBAR FILTERS -----------------
st.sidebar.markdown("<p style='font-size:11px; color:#64748B; margin-top:10px;'>Filter global telemetry records by geographic corridor and contract mode.</p>", unsafe_allow_html=True)

all_markets = sorted(df_raw['Market'].unique())
selected_markets = st.sidebar.multiselect("Continental Market", options=all_markets, default=all_markets)

filtered_by_market = df_raw[df_raw['Market'].isin(selected_markets)]
all_regions = sorted(filtered_by_market['Order Region'].unique())
selected_regions = st.sidebar.multiselect("Destination Hub Region", options=all_regions, default=all_regions)

all_modes = sorted(df_raw['Shipping Mode'].unique())
selected_modes = st.sidebar.multiselect("Carrier Transit Tier", options=all_modes, default=all_modes)

all_segments = sorted(df_raw['Customer Segment'].unique())
selected_segments = st.sidebar.multiselect("Account Segment", options=all_segments, default=all_segments)

# Filter Application
df = df_raw[
    (df_raw['Market'].isin(selected_markets)) &
    (df_raw['Order Region'].isin(selected_regions)) &
    (df_raw['Shipping Mode'].isin(selected_modes)) &
    (df_raw['Customer Segment'].isin(selected_segments))
]

kpi_dict = calculate_kpis(df)

# ----------------- HIGH-DENSITY METRIC STRIP -----------------
col_k1, col_k2, col_k3, col_k4, col_k5 = st.columns(5)

with col_k1:
    otdr_status = "status-critical" if kpi_dict['on_time_delivery_rate'] < 70 else "status-nominal"
    st.markdown(f"""
    <div class="kpi-container">
        <div class="kpi-label">On-Time Fulfillment</div>
        <div class="kpi-value">{kpi_dict['on_time_delivery_rate']:.1f}%</div>
        <span class="kpi-status-tag {otdr_status}">GAP: {kpi_dict['on_time_delivery_rate'] - 85.0:+.1f}%</span>
    </div>
    """, unsafe_allow_html=True)

with col_k2:
    delay_sign = "+" if kpi_dict['avg_delivery_delay'] > 0 else ""
    st.markdown(f"""
    <div class="kpi-container">
        <div class="kpi-label">Mean Transit Deviation</div>
        <div class="kpi-value">{delay_sign}{kpi_dict['avg_delivery_delay']:.2f}d</div>
        <span class="kpi-status-tag status-monitor">SCHEDULED VS REAL</span>
    </div>
    """, unsafe_allow_html=True)

with col_k3:
    st.markdown(f"""
    <div class="kpi-container">
        <div class="kpi-label">Late Risk Ratio</div>
        <div class="kpi-value">{kpi_dict['late_delivery_risk_ratio']:.1f}%</div>
        <span class="kpi-status-tag status-critical">CARRIER DEFAULT RISK</span>
    </div>
    """, unsafe_allow_html=True)

with col_k4:
    st.markdown(f"""
    <div class="kpi-container">
        <div class="kpi-label">Delayed Volume</div>
        <div class="kpi-value">{kpi_dict['delayed_orders_count']:,}</div>
        <span class="kpi-status-tag status-monitor">OF {kpi_dict['total_orders']:,} TOTAL</span>
    </div>
    """, unsafe_allow_html=True)

with col_k5:
    st.markdown(f"""
    <div class="kpi-container">
        <div class="kpi-label">Freight Value at Risk</div>
        <div class="kpi-value">${kpi_dict['total_sales']/1e6:.1f}M</div>
        <span class="kpi-status-tag status-nominal">NET: ${kpi_dict['total_profit']/1e6:.1f}M</span>
    </div>
    """, unsafe_allow_html=True)

# ----------------- MODULAR TABS -----------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "01 // Fulfillment Performance",
    "02 // Latency & Delay Gap",
    "03 // Modal Velocity Paradox",
    "04 // Geographic Friction Nodes",
    "05 // Pre-Dispatch Risk Engine"
])

# ----------------- TAB 1: FULFILLMENT PERFORMANCE -----------------
with tab1:
    col_t1_left, col_t1_right = st.columns([1, 2])
    with col_t1_left:
        st.plotly_chart(plot_delivery_classification_pie(df, is_dark=is_dark), use_container_width=True)
        st.plotly_chart(plot_kpi_gauge(kpi_dict['on_time_delivery_rate'], "SLA Adherence vs 85.0% Benchmark", is_dark=is_dark), use_container_width=True)

    with col_t1_right:
        st.plotly_chart(plot_delay_gap_histogram(df, is_dark=is_dark), use_container_width=True)
        st.markdown("""
        <div class="callout-box">
            <div class="callout-title">Operational Synthesis: Lead Time Asymmetry</div>
            <div class="callout-body">
                The global shipment distribution exhibits a pronounced right-skewed tail where delivery delay gaps extend up to +4 days beyond promised delivery dates. Crucially, <b>24.0% of all orders arrive ahead of schedule</b> (early fulfillment), indicating that physical line-haul transport capacity exists, but <b>scheduling calibration mismatches</b> produce an artificial 57.3% delayed order rate.
            </div>
        </div>
        """, unsafe_allow_html=True)

# ----------------- TAB 2: LATENCY & DELAY GAP -----------------
with tab2:
    col_t2_1, col_t2_2 = st.columns(2)
    with col_t2_1:
        seg_data = customer_segment_impact(df)
        st.plotly_chart(plot_customer_segment_exposure(seg_data, is_dark=is_dark), use_container_width=True)
        st.dataframe(
            seg_data[['Customer Segment', 'total_orders', 'on_time_rate', 'late_risk_pct', 'delayed_sales_exposure']],
            column_config={
                'delayed_sales_exposure': st.column_config.NumberColumn("Exposed Sales ($ USD)", format="$%.2f"),
                'on_time_rate': st.column_config.NumberColumn("On-Time Rate", format="%.1f%%"),
                'late_risk_pct': st.column_config.NumberColumn("Late Risk", format="%.1f%%"),
                'total_orders': st.column_config.NumberColumn("Shipment Count", format="%d")
            },
            hide_index=True,
            use_container_width=True
        )

    with col_t2_2:
        st.markdown("#### High-Friction Product Categories (Late Delivery Rate > 55%)")
        cat_df = df.groupby('Category Name').agg(
            volume=('Delivery_Delay_Gap', 'count'),
            avg_delay=('Delivery_Delay_Gap', 'mean'),
            late_ratio=('Late_delivery_risk', 'mean')
        ).query('volume > 500').sort_values(by='late_ratio', ascending=False).head(10).reset_index()
        cat_df['late_ratio'] = cat_df['late_ratio'] * 100.0

        st.dataframe(
            cat_df,
            column_config={
                'Category Name': "Product Category",
                'late_ratio': st.column_config.NumberColumn("Delay Risk", format="%.1f%%"),
                'avg_delay': st.column_config.NumberColumn("Mean Delay (Days)", format="+%.2fd"),
                'volume': st.column_config.NumberColumn("Volume", format="%d")
            },
            hide_index=True,
            use_container_width=True
        )

# ----------------- TAB 3: MODAL VELOCITY PARADOX -----------------
with tab3:
    mode_metrics = shipping_mode_efficiency_index(df)
    
    col_t3_a, col_t3_b = st.columns([3, 2])
    with col_t3_a:
        st.plotly_chart(plot_shipping_mode_comparison(mode_metrics, is_dark=is_dark), use_container_width=True)

    with col_t3_b:
        st.markdown("#### Shipping Mode Efficiency Benchmark")
        st.dataframe(
            mode_metrics[['Shipping Mode', 'total_orders', 'avg_sched_days', 'avg_real_days', 'on_time_rate', 'efficiency_index']],
            column_config={
                'efficiency_index': st.column_config.ProgressColumn("Efficiency Score", min_value=0, max_value=100, format="%.1f"),
                'on_time_rate': st.column_config.NumberColumn("On-Time %", format="%.1f%%"),
                'avg_sched_days': st.column_config.NumberColumn("Sched (d)", format="%.1f"),
                'avg_real_days': st.column_config.NumberColumn("Actual (d)", format="%.2f"),
                'total_orders': st.column_config.NumberColumn("Orders", format="%d")
            },
            hide_index=True,
            use_container_width=True
        )
        st.markdown(f"""
        <div class="callout-box" style="border-left-color: {'#F87171' if is_dark else '#DC2626'};">
            <div class="callout-title" style="color: {'#FCA5A5' if is_dark else '#DC2626'};">Diagnostic Revelation: The Express Shipping Paradox</div>
            <div class="callout-body">
                First Class shipments display a <b>95.3% delay risk</b> because the order reservation engine promises a 1-day delivery target, while physical line-haul, cross-dock sorting, and carrier handover require an empirical average of <b>2.44 days</b>. Recalibrating scheduling commitments from 1 day to 2 days eliminates this contractual penalty exposure immediately.
            </div>
        </div>
        """, unsafe_allow_html=True)

# ----------------- TAB 4: GEOGRAPHIC FRICTION NODES -----------------
with tab4:
    reg_metrics = regional_delay_index(df)
    st.plotly_chart(plot_regional_heatmap(reg_metrics, is_dark=is_dark), use_container_width=True)

    col_t4_l, col_t4_r = st.columns([3, 2])
    with col_t4_l:
        sample_subset = df.sample(min(2500, len(df)), random_state=42)
        st.plotly_chart(plot_geographic_scatter(sample_subset, is_dark=is_dark), use_container_width=True)

    with col_t4_r:
        st.markdown("#### Bottleneck Regional Corridors (RDI > 1.10)")
        st.dataframe(
            reg_metrics[['Market', 'Order Region', 'regional_delay_index', 'avg_delay', 'risk_status']].head(12),
            column_config={
                'regional_delay_index': st.column_config.NumberColumn("RDI Score", format="%.2f"),
                'avg_delay': st.column_config.NumberColumn("Mean Delay", format="+%.2fd"),
                'risk_status': "Friction Tier"
            },
            hide_index=True,
            use_container_width=True
        )

# ----------------- TAB 5: PRE-DISPATCH RISK ENGINE -----------------
with tab5:
    st.markdown("### Pre-Dispatch Carrier Handover Decision Console")
    st.markdown("<p style='font-size:12px; color:#64748B;'>Score prospective freight booking parameters against the Random Forest classifier (84.3% precision) before carrier tender.</p>", unsafe_allow_html=True)

    pipeline = load_trained_model()
    benchmarks = load_benchmark_results()

    col_p1, col_p2 = st.columns([1, 1])
    with col_p1:
        st.markdown("##### Booking Specifications")
        in_market = st.selectbox("Destination Continental Market", options=all_markets, index=0)
        market_regs = sorted(df_raw[df_raw['Market'] == in_market]['Order Region'].unique())
        in_region = st.selectbox("Destination Hub", options=market_regs, index=0)
        in_mode = st.selectbox("Contract Carrier Mode", options=all_modes, index=0)
        in_segment = st.selectbox("Account Priority Tier", options=all_segments, index=0)
        in_dept = st.selectbox("Product Line Department", options=sorted(df_raw['Department Name'].unique()), index=0)

        in_sched = st.slider("Contract Scheduled Window (Days)", min_value=0, max_value=6, value=2)
        in_price = st.number_input("Unit Product Price ($ USD)", min_value=5.0, max_value=2000.0, value=85.0, step=5.0)
        in_qty = st.slider("Consignment Unit Quantity", min_value=1, max_value=10, value=2)
        in_benefit = st.number_input("Expected Gross Margin ($ USD)", value=22.0, step=2.0)

        run_eval = st.button("RUN PRE-DISPATCH RISK EVALUATION", type="primary", use_container_width=True)

    with col_p2:
        st.markdown("##### Dispatch Clearance Verdict")
        if run_eval and pipeline is not None:
            input_payload = {
                'Shipping Mode': in_mode,
                'Market': in_market,
                'Order Region': in_region,
                'Customer Segment': in_segment,
                'Department Name': in_dept,
                'Days for shipment (scheduled)': in_sched,
                'Product Price': in_price,
                'Order Item Quantity': in_qty,
                'Sales per customer': in_price * in_qty,
                'Benefit per order': in_benefit
            }
            eval_res = predict_delay_risk(input_payload, pipeline)
            prob_pct = eval_res['late_probability'] * 100.0

            if eval_res['risk_level'] == "High Risk":
                box_border = "#F87171" if is_dark else "#DC2626"
                box_bg = "#450A0A" if is_dark else "#FEF2F2"
                box_title = "#FCA5A5" if is_dark else "#991B1B"
                box_text = "#FECACA" if is_dark else "#7F1D1D"
                st.markdown(f"""
                <div class="callout-box" style="border-left-color: {box_border}; background: {box_bg};">
                    <div class="callout-title" style="color: {box_title};">STATUS: DISPATCH HOLD RECOMMENDED (RISK: {prob_pct:.1f}%)</div>
                    <div class="callout-body" style="color: {box_text};">
                        This order profile has an elevated likelihood of exceeding promised delivery dates.
                        <br><br><b>Prescribed Dispatch Directives:</b>
                        <br>1. <b>Expedited Cross-Docking</b>: Route through priority container sorting lanes.
                        <br>2. <b>SLA Window Adjustment</b>: Extend contractual promise by +1 day in booking confirmation.
                        <br>3. <b>Carrier Escalation</b>: Re-tender consignment to Tier-1 dedicated line-haul transport.
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                box_border = "#34D399" if is_dark else "#059669"
                box_bg = "#064E3B" if is_dark else "#ECFDF5"
                box_title = "#6EE7B7" if is_dark else "#065F46"
                box_text = "#A7F3D0" if is_dark else "#064E3B"
                st.markdown(f"""
                <div class="callout-box" style="border-left-color: {box_border}; background: {box_bg};">
                    <div class="callout-title" style="color: {box_title};">STATUS: CLEARED FOR DISPATCH (RISK: {prob_pct:.1f}%)</div>
                    <div class="callout-body" style="color: {box_text};">
                        Consignment parameters align with historical on-time fulfillment baselines. Standard carrier tender approved.
                    </div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("##### Supervised Model Benchmark")
        b_df = pd.DataFrame(benchmarks).T
        st.dataframe(b_df.style.format("{:.4f}").highlight_max(axis=0, color='#065F46' if is_dark else '#D1FAE5'), use_container_width=True)

# Footer
st.markdown("---")
st.markdown(f"""
<div style="display:flex; justify-content:space-between; font-size:11px; color:{sub_color}; font-family:'JetBrains Mono', monospace; flex-wrap:wrap; gap:8px;">
    <span>APL LOGISTICS TELEMETRY CONSOLE // KWE GROUP GLOBAL OPERATIONS</span>
    <span>DECISION INTELLIGENCE SYSTEM // UNIFIED MENTOR RESEARCH</span>
</div>
""", unsafe_allow_html=True)
