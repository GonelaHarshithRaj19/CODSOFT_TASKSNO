# CodSoft Data Analytics Internship (`CODSOFT_TASKSNO`)

Complete end-to-end Data Analytics internship portfolio covering **Tasks 1, 2, and 3** using **Python, Pandas, NumPy, Matplotlib, Seaborn, SciPy, and Plotly**.

---

## Repository Structure

```text
CODSOFT_TASKSNO/
├── README.md
├── requirements.txt
├── data/
│   ├── generate_raw_dataset.py       # Reproducible messy dataset generator (1,560 rows)
│   ├── raw_ecommerce_sales.csv       # Raw dataset with intentional anomalies
│   └── cleaned_ecommerce_sales.csv   # Cleaned & feature-engineered dataset (1,500 rows)
├── Task_1_Data_Cleaning/
│   ├── task1_data_cleaning.py
│   ├── Task_1_Data_Cleaning.ipynb
│   └── cleaning_summary.md
├── Task_2_EDA/
│   ├── task2_eda.py
│   ├── Task_2_EDA.ipynb
│   ├── EDA_Findings_Report.md
│   └── plots/
│       ├── 01_distributions.png
│       ├── 02_correlation_heatmap.png
│       ├── 03_monthly_revenue_trend.png
│       ├── 04_outlier_detection.png
│       └── 05_category_region_performance.png
└── Task_3_Visualization_Dashboard/
    ├── task3_dashboard.py
    ├── Task_3_Data_Visualization.ipynb
    ├── interactive_dashboard.html    # Bonus: Interactive Plotly KPI & chart dashboard
    └── charts/
        ├── bar_revenue_by_category.png
        ├── line_monthly_sales_trend.png
        ├── pie_payment_share.png
        ├── histogram_order_value.png
        └── scatter_discount_vs_profit.png
```

---

## Tasks Completed

### Task 1: Data Cleaning & Preprocessing
- Imported and inspected `raw_ecommerce_sales.csv` (1,560 rows x 17 columns).
- Identified exact & near-duplicate `order_id` records, missing values across 8 columns, mixed date formats, `$` currency strings in `unit_price`, invalid quantities (`<= 0`, `"two"`), impossible ages (`<18` or `>90`), and inconsistent category/region/payment/status labels.
- Cleaned and standardized all columns, fixed data types, engineered 10 analytical features (`gross_amount`, `discount_amount`, `net_revenue`, `profit_margin_pct`, `order_year`, `order_month`, `order_quarter`, `day_of_week`, `age_group`), and exported `data/cleaned_ecommerce_sales.csv` (Bonus).

### Task 2: Exploratory Data Analysis (EDA)
- Computed descriptive statistics (mean, median, std, skewness, kurtosis) across numeric metrics.
- Identified Q4 seasonal demand spikes, category revenue vs. margin trade-offs, and discount-profit relationships.
- Detected high-value revenue outliers (IQR & Z-score) and negative-margin orders tied to `25%+` discounting.
- Answered key business questions in `Task_2_EDA/EDA_Findings_Report.md` (Bonus) supported by 5 exploratory plots.

### Task 3: Data Visualization Dashboard
- Built 5 customized static visualizations using **Matplotlib** & **Seaborn** (Bar chart, Line chart, Donut/Pie chart, Histogram + KDE, and Scatter plot).
- Built a self-contained **Interactive HTML Dashboard** (`Task_3_Visualization_Dashboard/interactive_dashboard.html`) using **Plotly** with KPI summary cards, range sliders, interactive legend filtering, and hover tooltips (Bonus).

---

## How to Run Locally

```bash
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run Tasks 1 -> 2 -> 3
python Task_1_Data_Cleaning/task1_data_cleaning.py
python Task_2_EDA/task2_eda.py
python Task_3_Visualization_Dashboard/task3_dashboard.py
```

Open `Task_3_Visualization_Dashboard/interactive_dashboard.html` in any web browser to explore the interactive dashboard.
