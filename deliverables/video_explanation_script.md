# Project 1: Video Walkthrough & Presentation Script
**Project Title:** Delivery Performance, Delay Risk, and Logistics Efficiency Analysis in Global Supply Chain Operations  
**Presenter:** Data Science Intern, Unified Mentor  
**Target Duration:** 5 to 7 Minutes  
**Format:** Screen Recording with Voiceover (showing GitHub code, Streamlit web app, and key findings)

---

### [00:00 - 00:45] Slide 1: Introduction & Project Context
*(Show title slide or opening screen of the Streamlit dashboard)*

> "Hello everyone! My name is [Your Name], and today I am thrilled to present my comprehensive data science project for my Unified Mentor internship: **Delivery Performance, Delay Risk, and Logistics Efficiency Analysis in Global Supply Chain Operations**, conducted in collaboration with **APL Logistics (KWE Group)**.
> 
> In modern global supply chain logistics, timely delivery is the lifeblood of customer retention and profitability. When deliveries are delayed, companies face severe SLA penalties, inflated warehousing costs, and customer churn. In this project, my goal was to provide operational transparency across 180,519 global shipments, identify root causes of delay, and build an interactive predictive intelligence tool to transition logistics teams from reactive firefighting to proactive operational control."

---

### [00:45 - 01:45] Slide 2: Problem Statement & Dataset Architecture
*(Show the dataset preview in Jupyter/VS Code or Streamlit metrics)*

> "Let's first examine the challenge and data. APL Logistics operates across 5 global markets and 23 regional hubs. Despite collecting detailed telemetry across 40 attributes—such as actual shipping duration, scheduled duration, late delivery risk, shipping modes, customer segments, and order profit—the organization lacked clear visibility into why shipments were delayed.
> 
> To solve this, I designed a structured analytical methodology:
> 1. First, **Data Cleaning and Validation**: removing inconsistencies and standardizing geographic fields.
> 2. Second, **Delivery Gap Calculation**: mathematically defining the Delay Gap as:
>    `Delay Gap = Days for shipping real minus Days for shipment scheduled`.
>    Deliveries were classified into Delayed, Exactly On-time, and Early.
> 3. Third, establishing core KPIs including the **On-Time Delivery Rate**, **Average Delivery Delay**, **Shipping Mode Efficiency Index (SMEI)**, and **Regional Delay Index (RDI)**."

---

### [01:45 - 03:00] Screen Walkthrough: Streamlit Web Application (Live Demo)
*(Switch screen to the running Streamlit web application at `localhost:8501`)*

> "Now, let me walk you through the live Streamlit web application I developed.
> 
> On the left sidebar, logistics managers have complete multi-dimensional filtering capabilities—filtering by Market, Order Region, Shipping Mode, and Customer Segment.
> 
> At the top of the dashboard, you see our executive KPI scorecards:
> - Our baseline **On-Time Delivery Rate** is currently **42.7%**, against our target of 85%.
> - The **Average Delivery Delay Gap** is **+0.57 days**.
> - The historical **Late Delivery Risk Ratio** stands at **54.8%**.
> - **Total Freight Value** is **$36.8 Million USD**, of which **$21.07 Million USD** is delayed sales exposure.
> 
> In **Tab 1: Delivery Performance Overview**, we have an interactive gauge chart and a bimodal distribution histogram of the Delay Gap. Interestingly, 24% of orders arrive early, showing that transport capacity exists, but scheduling calibration is misaligned.
> 
> In **Tab 2: Delay Risk Analysis**, we break down delay exposure across customer segments. Notice that Corporate clients alone represent **$6.38 Million** in delayed goods, creating critical SLA compliance risks."

---

### [03:00 - 04:15] Screen Walkthrough: Mode Paradox & Regional Heatmaps
*(Click into Tab 3: Shipping Mode Efficiency and Tab 4: Regional Heatmaps)*

> "One of the most profound discoveries of this research is what I termed the **'Express Shipping Mode Paradox'** in Tab 3.
> 
> Look at this comparison:
> - **Standard Class** has an on-time delivery rate of **60.2%**.
> - But **First Class** exhibits an astounding **95.3% late delivery rate**, and **Second Class** sits at **76.6%** late!
> 
> Why does this happen? The scheduling engine promises a 1-day delivery for First Class, but actual fulfillment takes an average of **2.00 days**. The failure is not carrier transit speed—it is **unrealistic promise-setting in the order booking system**.
> 
> In **Tab 4: Regional & Market Heatmaps**, we utilize our **Regional Delay Index (RDI)**. You can see elevated risk corridors highlighted in Central Africa (RDI of 1.20) and Central Asia (RDI of 1.15), the only two regions above the 1.10 high-risk threshold."

---

### [04:15 - 05:30] Tab 5: Machine Learning Predictive Simulator & Code Review
*(Click into Tab 5: Predictive Risk Simulator, test a sample prediction, then show VS Code)*

> "In **Tab 5**, we moved from diagnostic analytics to predictive artificial intelligence.
> 
> I built and evaluated three machine learning architectures: Logistic Regression, Random Forest, and Gradient Boosting. In rigorous benchmarking, **Random Forest** achieved the best performance with an **ROC-AUC of 0.7319** and a **Precision of 84.30%**.
> 
> As you can see right here in the simulator, a logistics dispatcher can input order parameters—like market, shipping mode, and scheduled days—and click 'Calculate Delivery Delay Risk'. The model instantly outputs the exact late delivery probability, categorizes the risk level, and recommends automated interventions—such as cross-dock priority handling or proactive client notifications.
> 
> In our codebase, everything is structured cleanly following enterprise best practices: modular pipelines in `src/`, cached Streamlit data loading, and pre-trained model artifacts in `models/`."

---

### [05:30 - 06:15] Slide / Conclusion: Strategic Recommendations
*(Show summary slide or concluding dashboard view)*

> "To conclude, this project provides APL Logistics with clear, high-impact business recommendations:
> 1. **Immediately recalibrate express shipping windows**: Increase First Class promise from 1 day to 2 days, because every First Class order in the dataset took exactly 2 days.
> 2. **Integrate the predictive risk model** into warehouse dispatch gates to flag high-risk orders before carrier handover.
> 3. **Protect Corporate SLAs** with automated early-warning notifications.
> 
> Thank you so much for watching my project demonstration. I look forward to your questions and feedback!"

