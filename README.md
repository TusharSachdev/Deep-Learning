# Deep Learning–Based Anomaly Detection and Forecasting in IT services Financial Transactions

This project demonstrates the use of **deep learning** to detect anomalies and forecast financial transactions in an **Odoo ERP system** using **PyTorch**. The goal is to identify unusual invoices, uncover high-risk partners, and provide actionable business insights for finance teams.

---

## Project Overview

Financial transactions in ERP systems often contain anomalies due to human errors, misconfigured prices, discounts, or potential fraud. Detecting these anomalies is crucial for finance teams to ensure accurate reporting and prevent financial losses.

This project uses **Deep Learning regression** and **Graph Neural Networks (GNNs)** to model relational patterns between partners and invoices. Additionally, **Bayesian Deep Learning** is used to quantify prediction uncertainty. Anomalies are flagged when actual invoice amounts significantly differ from predicted values.

---

## Tools & Techniques

- **Python 3.12**  
- **PyTorch** – Deep learning regression  
- **PyTorch Geometric** – Graph Neural Network modeling  
- **Pyro** – Bayesian Deep Learning for uncertainty quantification  
- **Pandas / NumPy** – Data manipulation  
- **Seaborn / Matplotlib** – Data visualization  
- **UMAP** – Dimensionality reduction for embedding visualization  

---

## Data Description

The dataset contains financial transaction invoices with the following key fields:

| Field              | Description                               |
|-------------------|-------------------------------------------|
| `id`              | Unique invoice identifier                  |
| `partner_name`    | Name of the partner/customer               |
| `amount_total`    | Actual invoice amount                      |
| `predicted_amount`| Predicted invoice amount by the model     |
| `error`           | Absolute difference between actual and predicted amounts |
| `anomaly`         | Boolean flag for invoices exceeding threshold |

### Sample Anomalous Invoices

| Invoice ID | Partner Name | Actual Amount | Predicted Amount | Error  | Observation |
|------------|--------------|---------------|-----------------|--------|-------------|
| 9          | Partner_2    | 570           | 1990.40         | 1420   | Much lower than predicted → possible data entry error or missing line items |
| 16         | Partner_4    | 918           | 2238.43         | 1320   | Low relative to expectation → check invoice content or misposting |
| 24         | Partner_5    | 4833          | 3481.28         | 1352   | Much higher than predicted → unusually large invoice; potential error or special case |
| 29         | Partner_6    | 547           | 1866.32         | 1319   | Extremely low → possible misapplied discount or missing data |

---

## Methodology

### 1️⃣ Data Preparation
- Simulated invoice dataset with features such as `partner_id`, `amount_total`, `invoice_date`.
- Graph construction for **GNN**:
  - Partner nodes connected to their invoices.
  - Edge list captures relational structure: `partner ↔ invoice`.
  - Node features initialized with invoice amounts.

### 2️⃣ Deep Learning Regression
- Predicts expected invoice amounts from historical patterns.
- **Loss Function:** Mean Squared Error (MSE)
- **Bayesian Autoencoder:** Provides prediction uncertainty using Pyro.

### 3️⃣ Graph Neural Networks (GNN)
- Models relational dependencies between partners and invoices.
- GCNConv layers learn how invoices relate to partner behavior and overall network patterns.
- Helps detect anomalies that are **network-dependent**, not just isolated deviations.

### 4️⃣ Anomaly Detection
- Compute absolute error: `error = |actual - predicted|`.
- Flag invoices above the **90th percentile** as anomalies.
- Anomalies capture extreme deviations and highlight **high-risk partners**.

### 5️⃣ Business Interpretation
- Review high-error invoices for operational issues or potential fraud.
- Identify partner-specific risks without assuming systemic partner-level problems.

---

## Anomaly Detection Insights

### 1️⃣ Observed Patterns

1. **Extremely Low Invoices** – IDs 9, 16, 29  
   - Much below predicted values → likely data entry errors, missing line items, or misapplied discounts.

2. **Extremely High Invoice** – ID 24  
   - Much higher than predicted → large one-time purchase, duplicate invoice, or potential fraud.

3. **Partner-specific Anomalies**  
   - Each anomaly corresponds to a different partner → mostly invoice-specific rather than systemic.

4. **Magnitude of Errors**  
   - All errors exceed 1,300 → high-priority cases for finance team review.

### 2️⃣ Top Partners by Total Anomaly Magnitude

| Partner Name | Total Anomaly Magnitude |
|--------------|------------------------|
| Partner_5    | 1352                   |
| Partner_2    | 1420                   |
| Partner_4    | 1320                   |
| Partner_6    | 1319                   |

> Highlights which partners present the highest financial risk and require immediate attention.

---

## Visualizations

### 1️⃣ Invoice Amount vs Predicted Amount
- Scatter plot of actual vs predicted invoice amounts.
- Anomalies marked in red (X markers).
- Helps finance teams visually detect extreme deviations.

### 2️⃣ Distribution of Prediction Errors
- Histogram with KDE of absolute errors.
- Threshold line marks top 10% anomalies.

### 3️⃣ UMAP 2D Embedding of Partner-Invoice Graph
- Visualizes GNN embeddings of invoices and partners.
- Partners in blue, invoices in orange, anomalies in red (X).

### 4️⃣ Top Partners by Anomaly Magnitude
- Bar chart showing cumulative deviation per partner.
- Quickly identifies **high-risk partners**.

> All plots can be found in the `/plots` folder if generated from the notebook.

---

## Business Interpretation & Key Takeaways

1. **Risk Identification by Partner**
   - Partner_5 is the riskiest → prioritize for audit.
   - Partners 2, 4, 6 → flagged for monitoring.

2. **Invoice Amount Patterns**
   - Some invoices are much lower than predicted → potential missing line items or misposting.
   - Others are much higher than predicted → possible duplicate or unusually large invoice.

3. **Operational Insights**
   - Finance teams can prioritize invoice verification.
   - Reduces miscalculations in cash flow forecasting.
   - Highlights partners requiring additional control or monitoring.

4. **Deep Learning Advantage**
   - Captures subtle anomalies not visible via simple rules.
   - GNN captures network-level deviations.
   - Bayesian DL quantifies uncertainty, improving risk assessment.

---

## Next Steps

1. **Investigate High-Error Invoices**
   - Compare with purchase orders or contracts.
   - Correct data errors or flag for potential fraud.

2. **Monitor High-Risk Partners**
   - Partner-level risk reports.
   - Implement additional audit or approval steps for risky partners.

3. **Model Refinement**
   - Include contextual data (seasonality, promotions, discounts) to improve prediction.
   - Continuous model retraining with new ERP transactions.

---

## Conclusion

This project demonstrates how **deep learning enhances ERP financial monitoring**:

- Automatically detects anomalous invoices.  
- Highlights high-risk partners.  
- Provides actionable insights for finance teams.  
- Improves operational efficiency and reduces risk.  

> Combining predictive modeling, GNN relational analysis, Bayesian uncertainty quantification, and visual dashboards makes this solution a robust ERP financial governance tool.

---

## License

This repository is open for **educational and demonstration purposes**.

