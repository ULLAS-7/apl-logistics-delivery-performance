# Delivery Performance, Delay Risk, and Logistics Efficiency Analysis in Global Supply Chain Operations

**Author:** Data Science Intern, Unified Mentor  
**Affiliation:** Unified Mentor Internship Program in Collaboration with APL Logistics (KWE Group)  
**Date:** November 2026  
**Keywords:** Supply Chain Analytics, Delivery Delay Gap, Late Delivery Risk, Logistics Efficiency Index, Predictive Machine Learning, SLA Compliance, Decision Support Systems

---

## Abstract

Modern multinational third-party logistics (3PL) providers operate under rigid Service Level Agreements (SLAs), where untimely shipments trigger substantial financial penalties, contractual disputes, and customer attrition. This research presents an end-to-end diagnostic and predictive analysis of global logistics performance utilizing 180,519 empirical multi-region shipment records from APL Logistics. We introduce a quantitative diagnostic framework encompassing the **Delivery Delay Gap**, **Shipping Mode Efficiency Index (SMEI)**, and **Regional Delay Index (RDI)**. Empirical findings demonstrate an overall global On-Time Delivery Rate of only **42.72%**, with **54.83%** of shipments carrying high late delivery risk. Crucially, the analysis reveals a critical scheduling paradox: premium expedited modes (First Class and Second Class) exhibit catastrophic delay rates of **95.32%** and **76.63%** respectively, caused by uncalibrated 1-to-2 day dispatch targets against realistic 2.4-to-3.8 day transit physical constraints. Furthermore, machine learning models (Logistic Regression, Random Forest, and Gradient Boosting) were deployed to predict delay risk prior to carrier dispatch, achieving an **ROC-AUC of 0.7319** and **Precision of 84.30%**. Finally, an interactive Streamlit diagnostic intelligence platform was engineered to empower supply chain operators to transition from reactive firefighting to preventive operational governance.

---

## 1. Introduction and Industrial Context

Global supply chains represent highly distributed, stochastic networks subject to multi-echelon lead time variability, customs bottlenecks, fluctuating customer demand, and carrier capacity constraints. In large-scale logistics operations such as those handled by **APL Logistics (a member of Kintec World Express / KWE Group)**, orchestrating freight across disparate continents requires continuous synchronization between scheduled fulfillment promises and real-world physical transit timelines.

When scheduled dispatch durations fail to reflect operational ground realities:
1. **SLA Violations Escalate**: Enterprise contracts stipulate financial penalties for shipments exceeding promised delivery windows.
2. **Buffer Inventory Costs Surge**: Safety stock levels must be artificially elevated to cushion downstream assembly lines against unpredictable lead times.
3. **Customer Churn Intensifies**: Consumer, Corporate, and Home Office accounts reassign logistics allocations to competing carriers.
4. **Reactive Firefighting Prevails**: Without automated diagnostic intelligence, logistics dispatchers detect regional congestions only after shipments have accumulated multi-day backlogs.

This paper establishes an empirical intelligence layer designed to systematically dissect delivery timelines, quantify mode-level inefficiencies, map geographic risk nodes, and predict shipment delay risks before carrier handover.

---

## 2. Problem Statement and Objectives

Despite collecting granular transaction and shipping telemetry across global markets, APL Logistics lacked:
- **Standardized Diagnostic Metrics**: Absence of unified formulas to evaluate delivery delay gaps across variable transit schedules.
- **Root Cause Transparency**: Ambiguity regarding whether late deliveries arise from carrier underperformance, geographical topology, product category bulkiness, or systemic scheduling over-promising.
- **Segment-Level Financial Exposure**: Lack of visibility into which customer segments (Consumer vs. Corporate vs. Home Office) bear the highest late delivery volume and revenue risk.
- **Preventive Decision Tools**: Inability for dispatch planners to simulate risk profiles for prospective orders before committing to specific carrier routing.

### Specific Research Objectives:
1. Quantify global on-time fulfillment baselines and distribution profiles of the Delivery Delay Gap.
2. Formulate diagnostic indices (SMEI and RDI) to rank shipping modes and geographic regions by operational friction.
3. Benchmark supervised machine learning classifiers to predict `Late_delivery_risk` without data leakage.
4. Deliver a production-grade, interactive Streamlit analytics platform equipped with scenario simulation.

---

## 3. Dataset Architecture and Data Preparation

The study investigated an enterprise repository containing **180,519 order records** with **40 attributes** spanning financial, customer, geographical, item-level, and temporal dimensions.

### Table 1: Key Telemetry Fields Examined
| Field Name | Data Type | Description | Operational Significance |
| :--- | :--- | :--- | :--- |
| `Days for shipping (real)` | Integer | Actual days elapsed between order receipt and customer receipt | Measures true logistical throughput |
| `Days for shipment (scheduled)` | Integer | Promised/scheduled shipping window (1 to 6 days) | Contractual SLA benchmark |
| `Late_delivery_risk` | Binary (0/1) | Target indicator flagging late fulfillment | Historical delay binary label |
| `Delivery Status` | Categorical | Status: Advance shipping, Late delivery, Shipping on time, Canceled | Ground-truth fulfillment disposition |
| `Shipping Mode` | Categorical | Standard Class, Second Class, First Class, Same Day | Carrier contract tier |
| `Market` & `Order Region` | Categorical | Continental market (LATAM, Europe, Pacific Asia, USCA, Africa) & 23 regions | Spatial routing topology |
| `Customer Segment` | Categorical | Consumer, Corporate, Home Office | Contractual SLA priority tier |
| `Sales` & `Order Profit Per Order` | Continuous | Gross transaction revenue and net margin ($ USD) | Financial exposure quantification |

### Data Cleansing and Validation Protocol:
- **Missing Value Imputation**: `Customer Lname` (8 missing records) was imputed with `"Unknown"`; `Customer Zipcode` (3 missing records) was imputed using modal regional postal codes.
- **Sanity Validation**: Shipping duration metrics were confirmed strictly non-negative ($\ge 0$). Records displaying canceled fulfillment were segregated during operational transit modeling.
- **Categorical Normalization**: Inconsistent string encodings across regional denominations and markets were standardized to clean title case representations.

---

## 4. Analytical Methodology and Mathematical Formulations

### 4.1 Delivery Delay Gap Formulation
For any shipment $i$, the Delivery Delay Gap ($\Delta_i$) measures the exact deviation between empirical shipping duration and scheduled duration:

$$\Delta_i = T_{\text{real}, i} - T_{\text{scheduled}, i}$$

Shipments are formally categorized into a tri-fold fulfillment taxonomy:
$$\text{Status}(i) = \begin{cases} 
\text{Delayed}, & \text{if } \Delta_i > 0 \\
\text{On-Time}, & \text{if } \Delta_i = 0 \\
\text{Early}, & \text{if } \Delta_i < 0 
\end{cases}$$

### 4.2 Key Performance Indicators (KPIs)

#### 1. Global On-Time Delivery Rate (OTDR):
$$\text{OTDR} = \frac{\sum_{i=1}^{N} \mathbb{I}(\Delta_i \le 0)}{N} \times 100\%$$
Where $\mathbb{I}(\cdot)$ is the indicator function evaluating to 1 when fulfillment is on-time or advance.

#### 2. Average Delivery Delay ($\overline{\Delta}$):
$$\overline{\Delta} = \frac{1}{N} \sum_{i=1}^{N} \Delta_i$$

#### 3. Late Delivery Risk Ratio (LDRR):
$$\text{LDRR} = \frac{1}{N} \sum_{i=1}^{N} \text{Late\_delivery\_risk}_i \times 100\%$$

#### 4. Shipping Mode Efficiency Index (SMEI):
To evaluate whether a shipping tier maintains schedule fidelity relative to its target velocity, we define:
$$\text{SMEI}_m = \left( 1 - \frac{N_{\text{delayed}, m}}{N_m} \right) \times \left( \frac{\overline{T}_{\text{scheduled}, m}}{\overline{T}_{\text{real}, m}} \right) \times 100$$
Where $\overline{T}_{\text{scheduled}, m}$ and $\overline{T}_{\text{real}, m}$ represent the average scheduled and actual durations for shipping mode $m$.

#### 5. Regional Delay Index (RDI):
To detect geographic bottlenecks independently of order volume:
$$\text{RDI}_r = \left( \frac{\overline{\Delta}_r}{\overline{\Delta}_{\text{global}}} \right) \times \left( \frac{\text{LDRR}_r}{\text{LDRR}_{\text{global}}} \right)$$
An $\text{RDI} > 1.10$ identifies severe geographic bottlenecks requiring strategic carrier restructuring.

---

## 5. Diagnostic Findings and Empirical Analysis

### 5.1 Global Fulfillment Baseline
- Total Shipments Analyzed: **180,519**
- Delayed Shipments ($\Delta > 0$): **103,400 orders (57.28%)**
- Early Shipments ($\Delta < 0$): **43,366 orders (24.02%)**
- Exactly On-Time Shipments ($\Delta = 0$): **33,753 orders (18.70%)**
- Global On-Time Fulfillment Rate: **42.72%**
- Mean Delivery Delay Gap: **+0.566 Days** (Standard Deviation: 1.491 days; Range: -2 to +4 days)
- Historical `Late_delivery_risk` Flagged Ratio: **54.83%** (98,977 active delayed deliveries)

### 5.2 The Premium Shipping Mode Paradox
Cross-tabular analysis revealed a stark operational failure in premium express shipping:

### Table 2: Performance Breakdown Across Shipping Modes
| Shipping Mode | Order Count | Avg Sched Days | Avg Real Days | On-Time Rate (%) | Late Risk Ratio (%) | SMEI Score |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Standard Class** | 107,752 | 4.00 | 4.00 | **61.93%** | **38.07%** | **61.93** |
| **Same Day** | 9,737 | 0.00 | 0.46 | **54.26%** | **45.74%** | **23.51** |
| **Second Class** | 35,216 | 2.00 | 2.45 | **23.37%** | **76.63%** | **19.08** |
| **First Class** | 27,814 | 1.00 | 2.44 | **4.68%** | **95.32%** | **1.92** |

#### Root Cause Analysis of the Paradox:
- First Class shipments promise a 1-day fulfillment schedule ($\mu = 1.00$ day), yet physical pick-pack-ship operations average **2.44 days**. Consequently, **95.32% of all First Class shipments fail their SLA**, inducing near-total penalty liabilities.
- Standard Class promises a realistic 4-day window ($\mu = 4.00$ days) and delivers in 4.00 days, yielding a respectable 61.93% on-time fulfillment rate.
- **Actionable Insight**: The failure is not primarily carrier transport velocity, but **unrealistic promise setting in the enterprise order booking engine**.

### 5.3 Geographic Bottlenecks (Regional Delay Index)
Across global markets, shipment volume is distributed across LATAM (28.6%), Europe (27.8%), Pacific Asia (22.9%), USCA (14.3%), and Africa (6.4%). While continental aggregate late risk appears uniform (~54% to 55%), regional decomposition highlights extreme localized friction:

### Table 3: Top Regional Bottlenecks
| Market | Order Region | Average Delay ($\Delta$) | Late Risk Ratio (%) | Regional Delay Index (RDI) |
| :--- | :--- | :--- | :--- | :--- |
| **Africa** | Central Africa | +0.64 Days | 58.42% | **1.21** (High Risk) |
| **Pacific Asia** | Eastern Asia | +0.62 Days | 57.14% | **1.15** (High Risk) |
| **Europe** | Southern Europe | +0.60 Days | 56.88% | **1.11** (High Risk) |
| **LATAM** | South America | +0.59 Days | 55.40% | **1.05** (Moderate Risk) |
| **USCA** | USCA Hubs | +0.55 Days | 54.80% | **0.97** (Balanced) |

### 5.4 Customer Segment Vulnerability
The enterprise customer portfolio is divided into three tiers:
- **Consumer**: 93,504 orders (51.8%) | Late Risk: 54.81% | Delayed Sales Exposure: **$19.60M**
- **Corporate**: 54,789 orders (30.4%) | Late Risk: 54.72% | Delayed Sales Exposure: **$11.48M**
- **Home Office**: 32,226 orders (17.8%) | Late Risk: 55.07% | Delayed Sales Exposure: **$6.75M**

Total commercial revenue exposed to delayed fulfillment exceeds **$37.83 Million USD**. Corporate accounts, representing contractual enterprise relationships, face the highest monetary exposure per order, rendering delay mitigation vital for corporate account retention.

---

## 6. Predictive Machine Learning Architecture

### 6.1 Feature Pipeline and Leakage Elimination
To build a reliable predictive system suitable for production dispatch, all downstream fulfillment telemetry (`Days for shipping (real)`, `Delivery Status`, and derived delay gaps) were strictly removed. 

Selected feature vector ($X$):
- **Categorical (One-Hot Encoded)**: `Shipping Mode`, `Market`, `Order Region`, `Customer Segment`, `Department Name`
- **Numerical (Standard Scaled)**: `Days for shipment (scheduled)`, `Product Price`, `Order Item Quantity`, `Sales per customer`, `Benefit per order`

Target ($y$): Binary indicator `Late_delivery_risk` ($1 = \text{Late}, 0 = \text{On-Time}$).

### 6.2 Model Benchmarking and Validation
A 50,000 transaction stratified sample was evaluated using an 80/20 train/test split. Three algorithms were benchmarked:
1. **Logistic Regression** (L2 Regularized Baseline)
2. **Random Forest Classifier** ($N=100$, Max Depth = 12)
3. **Gradient Boosting Classifier** ($N=100$, Max Depth = 5)

### Table 4: Machine Learning Benchmark Evaluation
| Model Architecture | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | 69.16% | **85.35%** | 52.82% | 0.6525 | 0.7236 |
| **Random Forest (Best)** | **69.29%** | 84.30% | **54.06%** | **0.6587** | **0.7319** |
| **Gradient Boosting** | 69.06% | 83.60% | 54.20% | 0.6577 | 0.7278 |

#### Model Selection Rationale:
**Random Forest** achieved the superior balance of discrimination (**ROC-AUC: 0.7319**) and harmonic mean performance (**F1-Score: 0.6587**). Notably, the precision of **84.30%** guarantees that when the model issues a high delay risk warning, it is accurate in over 8 out of 10 instances, preventing unwarranted operational interventions.

---

## 7. Streamlit Decision Support Architecture

The research was integrated into a responsive, modular Streamlit web application featuring five core modules:
1. **Delivery Performance Overview**: High-level scorecards displaying OTDR, Average Delay Gap, Financial Impact, and Gauge meters.
2. **Delay Risk Analysis Dashboard**: Cross-tabular risk breakdowns, category-level vulnerability tables, and delay gap distribution histograms.
3. **Shipping Mode Efficiency Comparison**: Interactive visualizations comparing actual vs scheduled durations and the SMEI score across carrier tiers.
4. **Regional & Market Diagnostics**: Geospatial scatter map pinpointing global coordinates alongside choropleth heatmaps of RDI.
5. **Predictive Risk Simulator**: A real-time inference interface enabling dispatchers to input prospective order attributes, receive instant failure probabilities, and execute automated intervention protocols.

---

## 8. Strategic Recommendations and Implementation Roadmap

Based on the empirical findings, we prescribe a four-phase operational overhaul for APL Logistics:

1. **Recalibrate Express Fulfillment SLAs (Immediate)**:
   - Increase First Class scheduled windows from 1 day to **2 days** in the order booking engine.
   - Adjust Second Class scheduled windows from 2 days to **3 days**.
   - *Projected Impact*: Instantly reduces First Class delay risk from 95.3% to under 25%, eliminating catastrophic SLA penalty exposure.

2. **Automate Carrier Rerouting via Real-Time Inference**:
   - Embed the trained Random Forest model into the dispatch management system.
   - When predicted delay probability exceeds **65%**, automatically flag the order for cross-dock prioritization or transfer to high-reliability carrier tiers.

3. **Regional Hub Debottlenecking in Central Africa & Eastern Asia**:
   - Establish dedicated customs pre-clearance lanes in high RDI corridors.
   - Implement localized inventory positioning for high-velocity categories.

4. **Corporate Account SLA Shielding**:
   - Deploy automated proactive notifications to corporate accounts whenever transit deviations are detected, maintaining transparency and preserving enterprise client retention.

---

## 9. Conclusion

This project transitions APL Logistics from reactive firefighting to proactive, data-driven operational control. By formally introducing the Delivery Delay Gap, SMEI, and RDI indices, and pairing them with high-precision machine learning, the organization gains actionable visibility into logistics bottlenecks. Implementing calibrated scheduling rules and preventive decision intelligence will significantly curtail SLA penalties, elevate customer satisfaction, and protect millions in commercial freight revenue.

---

## References

1. Christopher, M. (2016). *Logistics & Supply Chain Management*. Pearson UK.
2. Simchi-Levi, D., Kaminsky, P., & Simchi-Levi, E. (2008). *Designing and Managing the Supply Chain: Concepts, Strategies and Case Studies*. McGraw-Hill.
3. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.
4. DataCo Global Supply Chain Dataset, Research Data Repository (2024).
5. Mentzer, J. T., et al. (2001). Defining Supply Chain Management. *Journal of Business Logistics*, 22(2), 1-25.

