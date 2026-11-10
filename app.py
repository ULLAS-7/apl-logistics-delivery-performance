"""
Streamlit Web Application:
Delivery Performance, Delay Risk, and Logistics Efficiency Analysis in Global Supply Chain Operations.
Organization: APL Logistics (KWE Group) / Unified Mentor Internship
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys

# Ensure src is on path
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
    COLOR_PALETTE
)
from src.models import load_trained_model, load_benchmark_results, predict_delay_risk

# Page Configuration
st.set_page_config(
    page_title="APL Logistics | Delivery Performance & Delay Risk Dashboard",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for executive aesthetics
st.markdown("""
<style>
    .main-header {
        font-size: 28px;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 2px;
    }
    .sub-header {
        font-size: 15px;
        color: #4B5563;
        margin-bottom: 20px;
    }
    .metric-card {
        background-color: #FFFFFF;
        border-radius: 8px;
        padding: 16px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.12), 0 1px 2px rgba(0,0,0,0.24);
        border-left: 4px solid #1E3A8A;
    }
    .metric-val {
        font-size: 26px;
        font-weight: 700;
        color: #111827;
    }
    .metric-label {
        font-size: 13px;
        color: #6B7280;
        font-weight: 500;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 16px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 48px;
        white-space: pre-wrap;
        font-weight: 600;
        font-size: 15px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner="Loading global supply chain data...")
def get_data():
    return load_and_preprocess_data()

try:
    df_raw = get_data()
except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()

# SIDEBAR FILTERS
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/thumb/e/e0/APL_Logistics_logo.svg/320px-APL_Logistics_logo.svg.png", width=180) if False else None
st.sidebar.title("🚢 Supply Chain Filters")
st.sidebar.markdown("Filter enterprise shipments across global operational nodes.")

# Market Filter
all_markets = sorted(df_raw['Market'].unique())
selected_markets = st.sidebar.multiselect("Market Region", options=all_markets, default=all_markets)

# Filter regions based on market selection
filtered_by_market = df_raw[df_raw['Market'].isin(selected_markets)]
all_regions = sorted(filtered_by_market['Order Region'].unique())
selected_regions = st.sidebar.multiselect("Order Region", options=all_regions, default=all_regions)

# Shipping Mode Filter
all_modes = sorted(df_raw['Shipping Mode'].unique())
selected_modes = st.sidebar.multiselect("Shipping Mode", options=all_modes, default=all_modes)

# Customer Segment Filter
all_segments = sorted(df_raw['Customer Segment'].unique())
selected_segments = st.sidebar.multiselect("Customer Segment", options=all_segments, default=all_segments)

# Apply Filters
df = df_raw[
    (df_raw['Market'].isin(selected_markets)) &
    (df_raw['Order Region'].isin(selected_regions)) &
    (df_raw['Shipping Mode'].isin(selected_modes)) &
    (df_raw['Customer Segment'].isin(selected_segments))
]

# Header Title
st.markdown('<div class="main-header">APL Logistics: Global Delivery Performance & Delay Risk Analytics</div>', unsafe_allow_html=True)
st.markdown(f'<div class="sub-header">Diagnostic intelligence and risk mitigation engine | Analyzing <b>{len(df):,}</b> active shipments</div>', unsafe_allow_html=True)

# Top KPIs Row
kpi_dict = calculate_kpis(df)

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric(
        label="On-Time Delivery Rate",
        value=f"{kpi_dict['on_time_delivery_rate']:.1f}%",
        delta=f"{kpi_dict['on_time_delivery_rate'] - 85.0:.1f}% vs Target (85%)"
    )
with col2:
    st.metric(
        label="Avg Delivery Delay Gap",
        value=f"{kpi_dict['avg_delivery_delay']:+.2f} Days",
        delta=f"Scheduled vs Real"
    )
with col3:
    st.metric(
        label="Late Delivery Risk Ratio",
        value=f"{kpi_dict['late_delivery_risk_ratio']:.1f}%",
        delta="Historical late flag"
    )
with col4:
    st.metric(
        label="Delayed Orders Volume",
        value=f"{kpi_dict['delayed_orders_count']:,}",
        delta=f"{(kpi_dict['delayed_orders_count']/max(kpi_dict['total_orders'],1)*100):.1f}% of filtered"
    )
with col5:
    st.metric(
        label="Total Sales Value",
        value=f"${kpi_dict['total_sales']/1e6:.2f}M",
        delta=f"Net Profit: ${kpi_dict['total_profit']/1e6:.2f}M"
    )

st.markdown("---")

# Main Dashboard Navigation Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Delivery Performance Overview",
    "⚠️ Delay Risk Analysis",
    "🚚 Shipping Mode Efficiency",
    "🗺️ Regional & Market Heatmaps",
    "🔮 Predictive Risk Simulator"
])

# ----------------- TAB 1: DELIVERY PERFORMANCE OVERVIEW -----------------
with tab1:
    st.subheader("Fulfillment Distribution & Baseline Logistics Performance")
    col_t1_1, col_t1_2 = st.columns([1, 2])
    
    with col_t1_1:
        st.plotly_chart(plot_delivery_classification_pie(df), use_container_width=True)
        st.plotly_chart(plot_kpi_gauge(kpi_dict['on_time_delivery_rate'], "On-Time Rate vs 85% Target"), use_container_width=True)

    with col_t1_2:
        st.plotly_chart(plot_delay_gap_histogram(df), use_container_width=True)
        st.markdown("""
        **Key Diagnostic Takeaways:**
        - **Bimodal Lead Time Discrepancy**: Deliveries show a significant right-skewed delay distribution where shipments deviate up to +4 days beyond contractual SLAs.
        - **Early vs Delayed Balance**: 24.0% of orders arrive ahead of schedule, proving capacity exists, but scheduling calibration mismatches create a 57.3% delayed order rate.
        - **Operational Baseline**: Current global on-time fulfillment of 42.7% requires standardizing dispatch lead times across hub corridors.
        """)

# ----------------- TAB 2: DELAY RISK ANALYSIS DASHBOARD -----------------
with tab2:
    st.subheader("Deep-Dive Delay Risk & Segment Exposure")
    col_t2_1, col_t2_2 = st.columns(2)
    
    with col_t2_1:
        seg_metrics = customer_segment_impact(df)
        st.plotly_chart(plot_customer_segment_exposure(seg_metrics), use_container_width=True)
        st.dataframe(
            seg_metrics[['Customer Segment', 'total_orders', 'on_time_rate', 'late_risk_pct', 'delayed_sales_exposure']],
            column_config={
                'delayed_sales_exposure': st.column_config.NumberColumn("Delayed Sales ($)", format="$%.2f"),
                'on_time_rate': st.column_config.NumberColumn("On-Time Rate", format="%.1f%%"),
                'late_risk_pct': st.column_config.NumberColumn("Late Risk %", format="%.1f%%"),
                'total_orders': st.column_config.NumberColumn("Total Orders", format="%d")
            },
            hide_index=True,
            use_container_width=True
        )

    with col_t2_2:
        st.markdown("#### Delivery Status vs Risk Breakdown")
        status_crosstab = pd.crosstab(
            df['Delivery Status'],
            df['Delivery_Classification'],
            margins=True
        )
        st.write(status_crosstab)
        
        st.markdown("#### Category Level Delay Vulnerability (Top 10)")
        cat_risk = df.groupby('Category Name').agg(
            order_count=('Delivery_Delay_Gap', 'count'),
            avg_delay=('Delivery_Delay_Gap', 'mean'),
            late_rate=('Late_delivery_risk', 'mean')
        ).query('order_count > 500').sort_values(by='late_rate', ascending=False).head(10).reset_index()
        
        cat_risk['late_rate'] = cat_risk['late_rate'] * 100.0
        st.dataframe(
            cat_risk,
            column_config={
                'late_rate': st.column_config.NumberColumn("Late Risk %", format="%.1f%%"),
                'avg_delay': st.column_config.NumberColumn("Avg Delay (Days)", format="%.2f"),
                'order_count': st.column_config.NumberColumn("Order Count", format="%d")
            },
            hide_index=True,
            use_container_width=True
        )

# ----------------- TAB 3: SHIPPING MODE COMPARISON -----------------
with tab3:
    st.subheader("Shipping Mode Efficiency & SLA Adherence")
    mode_df = shipping_mode_efficiency_index(df)
    
    col_t3_1, col_t3_2 = st.columns([3, 2])
    with col_t3_1:
        st.plotly_chart(plot_shipping_mode_comparison(mode_df), use_container_width=True)

    with col_t3_2:
        st.markdown("#### Shipping Mode Efficiency Index (SMEI)")
        st.dataframe(
            mode_df[['Shipping Mode', 'total_orders', 'avg_real_days', 'avg_sched_days', 'efficiency_index', 'on_time_rate']],
            column_config={
                'efficiency_index': st.column_config.ProgressColumn("Efficiency Score", min_value=0, max_value=100, format="%.1f"),
                'on_time_rate': st.column_config.NumberColumn("On-Time %", format="%.1f%%"),
                'avg_real_days': st.column_config.NumberColumn("Actual Days", format="%.2f"),
                'avg_sched_days': st.column_config.NumberColumn("Sched Days", format="%.2f"),
                'total_orders': st.column_config.NumberColumn("Orders", format="%d")
            },
            hide_index=True,
            use_container_width=True
        )
        st.warning("""
        ⚠️ **Critical Operational Finding**:
        **First Class** shipments exhibit a **95.3% Late Risk** because scheduled shipping is set to an unrealistic **1-day target**, whereas actual transit averages **2.4 days**. Recalibrating dispatch rules will immediately eliminate SLA penalty defaults.
        """)

# ----------------- TAB 4: REGIONAL & MARKET HEATMAPS -----------------
with tab4:
    st.subheader("Geographical Distribution & Regional Delay Hotspots")
    reg_df = regional_delay_index(df)
    
    st.plotly_chart(plot_regional_heatmap(reg_df), use_container_width=True)
    
    col_t4_1, col_t4_2 = st.columns([3, 2])
    with col_t4_1:
        sample_size = min(3000, len(df))
        df_geo_sample = df.sample(sample_size, random_state=42)
        st.plotly_chart(plot_geographic_scatter(df_geo_sample), use_container_width=True)
        
    with col_t4_2:
        st.markdown("#### High-Risk Regional Nodes (Regional Delay Index > 1.0)")
        st.dataframe(
            reg_df[['Market', 'Order Region', 'regional_delay_index', 'late_risk', 'risk_status']].head(12),
            column_config={
                'regional_delay_index': st.column_config.NumberColumn("Delay Index", format="%.2f"),
                'late_risk': st.column_config.NumberColumn("Late Risk %", format="%.1f%%")
            },
            hide_index=True,
            use_container_width=True
        )

# ----------------- TAB 5: PREDICTIVE RISK SIMULATOR -----------------
with tab5:
    st.subheader("Predictive Delay Risk Engine & Dispatch Decision Support")
    st.markdown("Leverage the trained Machine Learning model to simulate shipment late risk before carrier handover.")

    pipeline = load_trained_model()
    benchmarks = load_benchmark_results()

    col_sim_1, col_sim_2 = st.columns([1, 1])

    with col_sim_1:
        st.markdown("##### 📝 Configure Order Parameters")
        sim_market = st.selectbox("Destination Market", options=all_markets, index=0)
        sim_regions = sorted(df_raw[df_raw['Market'] == sim_market]['Order Region'].unique())
        sim_region = st.selectbox("Order Region", options=sim_regions, index=0)
        sim_mode = st.selectbox("Shipping Mode", options=all_modes, index=0)
        sim_segment = st.selectbox("Customer Segment", options=all_segments, index=0)
        sim_dept = st.selectbox("Department Name", options=sorted(df_raw['Department Name'].unique()), index=0)
        
        sim_sched = st.slider("Days for shipment (scheduled)", min_value=0, max_value=6, value=2)
        sim_price = st.number_input("Product Price ($)", min_value=5.0, max_value=2000.0, value=120.0, step=10.0)
        sim_qty = st.slider("Order Item Quantity", min_value=1, max_value=10, value=2)
        sim_sales = sim_price * sim_qty
        sim_benefit = st.number_input("Estimated Benefit per Order ($)", value=25.0, step=5.0)

        predict_btn = st.button("🚀 Calculate Delivery Delay Risk", type="primary")

    with col_sim_2:
        st.markdown("##### 📈 Risk Prediction & Recommended Mitigation")
        if predict_btn and pipeline is not None:
            input_dict = {
                'Shipping Mode': sim_mode,
                'Market': sim_market,
                'Order Region': sim_region,
                'Customer Segment': sim_segment,
                'Department Name': sim_dept,
                'Days for shipment (scheduled)': sim_sched,
                'Product Price': sim_price,
                'Order Item Quantity': sim_qty,
                'Sales per customer': sim_sales,
                'Benefit per order': sim_benefit
            }
            res = predict_delay_risk(input_dict, pipeline)
            prob = res['late_probability']
            
            if res['risk_level'] == "High Risk":
                st.error(f"⚠️ **High Delay Risk Predicted: {prob*100:.1f}% Probability of Late Delivery**")
                st.markdown("""
                **Recommended Interventions:**
                1. **Dispatch Upgrade**: Pre-clear customs documentation at the regional cross-dock.
                2. **Carrier Handshake**: Route via certified carrier tier with guaranteed SLAs.
                3. **Customer Communication**: Notify corporate customer of revised fulfillment window to protect SLA penalties.
                """)
            elif res['risk_level'] == "Moderate Risk":
                st.warning(f"⚡ **Moderate Delay Risk: {prob*100:.1f}% Probability of Late Delivery**")
                st.markdown("**Intervention**: Monitor regional hub throughput and adjust scheduled promise window by +1 day.")
            else:
                st.success(f"✅ **Low Delay Risk: {prob*100:.1f}% Probability of Late Delivery**")
                st.markdown("**Status**: Order fulfillment parameters are within SLA tolerance margins.")

            # Gauge for predicted risk
            fig_pred = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100.0,
                title={'text': "Predicted Late Delivery Probability (%)"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "#EF4444" if prob > 0.5 else "#10B981"},
                    'steps': [
                        {'range': [0, 40], 'color': "#D1FAE5"},
                        {'range': [40, 65], 'color': "#FEF3C7"},
                        {'range': [65, 100], 'color': "#FEE2E2"}
                    ]
                }
            ))
            fig_pred.update_layout(height=240, margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(fig_pred, use_container_width=True)

        st.markdown("##### 🏆 Model Benchmark & Explainability")
        st.write("Model performance across 50,000 holdout transactions:")
        benchmark_df = pd.DataFrame(benchmarks).T
        st.dataframe(benchmark_df.style.format("{:.4f}").highlight_max(axis=0, color='#D1FAE5'), use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #6B7280; font-size: 13px;">
    Unified Mentor Data Science Internship Project | APL Logistics Diagnostic Intelligence Platform<br>
    Built with Python, Scikit-Learn, Plotly & Streamlit
</div>
""", unsafe_allow_html=True)
