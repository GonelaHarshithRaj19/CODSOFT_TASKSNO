# Task 2: Exploratory Data Analysis (EDA) Findings Report

## 1. Executive Summary
- **Dataset Analyzed**: 1,500 unique e-commerce orders spanning `2024-01-01` to `2025-12-31` across 409 customers.
- **Total Net Revenue**: $311,444.92
- **Total Profit**: $92,310.93 (**29.64%** overall profit margin)
- **Average Order Value (AOV)**: $207.63 (Median: $131.58, indicating right-skewed bulk/high-ticket orders)

## 2. Descriptive Statistics Overview
```text
                    count    mean     std    min     50%      max  skewness
customer_age       1500.0   32.78    9.15  18.00   33.00    65.00      0.22
unit_price         1500.0  105.50   68.85  20.99   93.09   348.47      1.26
quantity           1500.0    2.23    1.91   1.00    2.00    15.00      3.33
discount_pct       1500.0   10.14    8.95   0.00   10.00    35.00      0.65
net_revenue        1500.0  207.63  257.45  16.27  131.58  2738.70      4.51
profit             1500.0   61.54   69.56 -75.84   42.45   904.00      4.66
profit_margin_pct  1500.0   34.89   14.41 -11.92   34.31   220.39      1.70
rating             1500.0    3.94    0.73   1.20    4.10     5.00     -0.64
```

## 3. Outlier & Anomaly Analysis
- **IQR Method (`net_revenue > $516.45`)**: Identified **108** high-value outlier orders (7.20% of dataset), predominantly driven by Corporate multi-unit purchases of Electronics and Home & Kitchen appliances.
- **Z-Score Method (`|z| > 3.0`)**: Flagged **27** extreme revenue orders (max single order: $2,738.70).
- **Profit Outliers & Negative-Profit Orders**: Identified **12** orders with negative profit (0.80%), heavily concentrated in orders carrying discounts of **25%+** (average margin drops from **39.25%** at `<=10%` discount to **18.72%** at `>=25%` discount).

## 4. Answers to Key Business Questions
1. **Which product category drives the highest revenue vs. highest margin?**
   - **Highest Revenue**: **Electronics** generated **$128,065.54** across 392 orders (41.1% of total revenue).
   - **Highest Margin**: **Beauty & Personal Care** achieved the strongest profit margin at **42.93%**.
2. **When do sales peak and dip (seasonality)?**
   - **Peak Month**: **2025-11** with **$24,604.63** across 106 orders (Q4 holiday/festive surge).
   - **Slowest Month**: **2024-04** with **$5,273.80** across 32 orders.
3. **Which customer segments and regions perform best?**
   - **Largest Segment by Revenue**: **Consumer** ($142,859.63, 832 orders).
   - **Highest AOV Segment**: **Corporate** orders average **$312.80** per order with **3.42** units/order.
   - **Leading Region**: **North** leads with **$99,916.15** in revenue and **$28,846.92** in profit.
4. **What is the fulfillment & return profile?**
   - Delivered: **77.67%** | Shipped: **10.60%** | Cancelled: **7.27%** | Returned: **4.47%**.

## 5. Key Recommendations
- **Cap Unconditional Discounts at 20%**: Require manager approval or minimum quantity thresholds for `>=25%` discounts to eliminate negative-margin orders.
- **Scale Corporate Bulk Bundles**: Corporate buyers generate larger basket sizes; targeted Q4 B2B bundles in Electronics and Home & Kitchen can amplify margins.
- **Pre-Q4 Inventory Staging**: Ramp up inventory in September ahead of the October–December demand spike.

## 6. Generated EDA Visualizations
- `plots/01_distributions.png`
- `plots/02_correlation_heatmap.png`
- `plots/03_monthly_revenue_trend.png`
- `plots/04_outlier_detection.png`
- `plots/05_category_region_performance.png`
