# Delivery Performance, Delay Risk, and Logistics Efficiency Analysis in Global Supply Chain Operations

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-5.18+-green.svg)](https://plotly.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Organization:** APL Logistics (KWE Group) | **Internship:** Unified Mentor Data Science Internship  
**Author:** Data Science Intern  

---

## 📌 Executive Overview
APL Logistics manages high-velocity, multi-regional shipping operations globally. In modern supply chains, delivery delays lead directly to SLA breaches, customer churn, and excessive buffer warehousing costs. This repository houses an end-to-end diagnostic analytics and machine learning platform built on **180,519 empirical multi-region shipment records**.

### Key Deliverables:
- 📑 **Research Paper**: Full academic methodology, mathematical formulation, and empirical findings ([Read Paper](deliverables/research_paper.md)).
- 📊 **Executive Summary**: Strategic briefing for executive leadership and stakeholders ([Read Brief](deliverables/executive_summary.md)).
- 🚀 **Streamlit Web Application**: Multi-module interactive analytics and delay simulation dashboard (`app.py`).
- 🎥 **Video Walkthrough Scripts**: Detailed screen-by-screen presentation and feedback scripts ([Video Walkthrough Script](deliverables/video_explanation_script.md) | [Internship Feedback Script](deliverables/internship_feedback_video_script.md)).

---

## 🔬 Core Diagnostic Findings
- **Baseline Global Performance**: Global On-Time Delivery Rate (OTDR) is **42.72%**, with **54.83%** of shipments carrying high delay risk.
- **The Express Shipping Paradox**:
  - **First Class Shipments**: **95.32% Late Risk** (Scheduled: 1 day; Actual: 2.00 days).
  - **Second Class Shipments**: **76.63% Late Risk** (Scheduled: 2 days; Actual: 3.99 days).
  - **Standard Class Shipments**: **38.07% Late Risk** (Scheduled: 4 days; Actual: 4.00 days).
  - *Root Cause*: Over-promising in the order booking system rather than carrier transit failure.
- **Financial Exposure**: **$21.07 Million USD** in delayed sales exposure out of **$36.78 Million USD** in total sales, including **$6.38 Million** in corporate accounts.
- **Predictive ML Accuracy**: Random Forest classifier achieves **84.30% Precision** and **0.7319 ROC-AUC** for pre-dispatch delay risk detection.

---

## 🏗️ Project Architecture
```
Project_1_Supply_Chain_Logistics/
├── app.py                      # Multi-module Streamlit Analytics Web Application
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # Data validation, cleaning, and delay gap calculation
│   ├── metrics.py              # KPI engine (OTDR, Delay Gap, SMEI, RDI, Segment Exposure)
│   ├── visualizations.py       # Interactive Plotly figures, heatmaps, and geographic maps
│   └── models.py               # ML pipeline loading, scoring, and simulation logic
├── models/
│   ├── best_delay_risk_model.joblib  # Trained Random Forest Scikit-Learn pipeline
│   └── model_benchmark_results.joblib # Benchmarks across algorithms
├── deliverables/
│   ├── research_paper.md       # Comprehensive academic research paper
│   ├── research_paper.pdf      # Publication-ready PDF document
│   ├── executive_summary.md    # Briefing for executive leadership
│   ├── video_explanation_script.md   # Spoken walkthrough video script
│   └── internship_feedback_video_script.md # Internship experience video script
├── requirements.txt            # Python dependencies
├── README.md                   # Repository documentation
└── .streamlit/
    └── config.toml             # Custom UI theme styling
```

---

## 📐 Mathematical Formulation of KPIs
1. **Delivery Delay Gap ($\Delta$)**:
   $$\Delta = \text{Days for shipping (real)} - \text{Days for shipment (scheduled)}$$
2. **On-Time Delivery Rate (OTDR)**:
   $$\text{OTDR} = \frac{\sum \mathbb{I}(\Delta \le 0)}{N} \times 100\%$$
3. **Shipping Mode Efficiency Index (SMEI)**:
   $$\text{SMEI}_m = \left( 1 - \frac{N_{\text{delayed}, m}}{N_m} \right) \times \left( \frac{\overline{T}_{\text{scheduled}, m}}{\overline{T}_{\text{real}, m}} \right) \times 100$$
4. **Regional Delay Index (RDI)**:
   $$\text{RDI}_r = \left( \frac{\overline{\Delta}_r}{\overline{\Delta}_{\text{global}}} \right) \times \left( \frac{\text{LDRR}_r}{\text{LDRR}_{\text{global}}} \right)$$

---

## 🚀 Quickstart & Installation

### 1. Clone & Navigate to Repository
```bash
git clone <your-repository-url>
cd Project_1_Supply_Chain_Logistics
```

### 2. Set Up Virtual Environment & Install Dependencies
```bash
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Launch Streamlit Web Application
```bash
streamlit run app.py
```
Open your browser and navigate to `http://localhost:8501`.

---

## 📊 Dashboard Modules
- **Module 1: Delivery Performance Overview**: Real-time KPI cards, OTDR gauge, and fulfillment disposition pie charts.
- **Module 2: Delay Risk Analysis Dashboard**: Delay gap histograms, category vulnerability rankings, and segment exposure tables.
- **Module 3: Shipping Mode Comparison**: SLA compliance bar charts and SMEI efficiency scorecards.
- **Module 4: Regional & Market Heatmaps**: Geospatial scatter maps and Regional Delay Index heatmaps.
- **Module 5: Predictive Risk Simulator**: Interactive what-if dispatch tool estimating late probability for prospective shipments.

---

## 📜 Citation & Credits
Developed as part of the Unified Mentor Data Science Internship program. Dataset provided courtesy of APL Logistics / KWE Group empirical operations.

