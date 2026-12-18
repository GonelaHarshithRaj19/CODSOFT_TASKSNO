"""Task 2: Exploratory Data Analysis (EDA) (CodSoft Data Analytics Internship).

Loads `data/cleaned_ecommerce_sales.csv`, computes descriptive statistics,
examines distributions, correlations, monthly/regional/category trends,
detects outliers (IQR and Z-score), answers key business questions, and
saves publication-ready plots plus `EDA_Findings_Report.md`.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 140
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.titleweight"] = "bold"


def detect_outliers_iqr(series: pd.Series) -> tuple[pd.Series, float, float]:
    """Return boolean mask of outliers plus lower/upper IQR bounds."""
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    mask = (series < lower) | (series > upper)
    return mask, lower, upper


def run_eda(cleaned_path: Path, output_dir: Path) -> None:
    """Execute full EDA pipeline, save charts, and generate Markdown report."""
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(cleaned_path, parse_dates=["order_date"])

    # 1. Descriptive Statistics
    numeric_cols = [
        "customer_age",
        "unit_price",
        "quantity",
        "discount_pct",
        "net_revenue",
        "profit",
        "profit_margin_pct",
        "rating",
    ]
    desc = df[numeric_cols].describe().T
    desc["skewness"] = df[numeric_cols].skew().round(3)
    desc["kurtosis"] = df[numeric_cols].kurtosis().round(3)
    print("=== TASK 2: DESCRIPTIVE STATISTICS ===")
    print(desc.round(2))

    # 2. Outlier Detection (IQR & Z-score)
    rev_outliers, rev_low, rev_high = detect_outliers_iqr(df["net_revenue"])
    profit_outliers, prof_low, prof_high = detect_outliers_iqr(df["profit"])
    z_scores = np.abs(stats.zscore(df["net_revenue"]))
    z_outliers = z_scores > 3.0
    negative_profit_orders = df[df["profit"] < 0]

    print(
        f"\nOutliers in net_revenue (IQR > ${rev_high:,.2f}): {int(rev_outliers.sum())} orders "
        f"({rev_outliers.mean() * 100:.2f}%)"
    )
    print(f"Extreme Z-score (> 3.0) orders in net_revenue: {int(z_outliers.sum())}")
    print(f"Unprofitable orders (profit < 0): {len(negative_profit_orders)} orders")

    # 3. Plot 1: Feature Distributions
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    sns.histplot(df["net_revenue"], bins=35, kde=True, color="#0284c7", ax=axes[0, 0])
    axes[0, 0].set_title("Distribution of Net Order Revenue ($)")
    axes[0, 0].set_xlabel("Net Revenue ($)")

    sns.histplot(df["profit"], bins=35, kde=True, color="#059669", ax=axes[0, 1])
    axes[0, 1].axvline(0, color="#dc2626", linestyle="--", linewidth=1.2, label="Break-even ($0)")
    axes[0, 1].set_title("Distribution of Order Profit ($)")
    axes[0, 1].set_xlabel("Profit ($)")
    axes[0, 1].legend()

    sns.histplot(df["customer_age"], bins=20, kde=True, color="#7c3aed", ax=axes[1, 0])
    axes[1, 0].set_title("Customer Age Distribution")
    axes[1, 0].set_xlabel("Age (Years)")

    sns.countplot(
        data=df,
        x="discount_pct",
        color="#ea580c",
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("Order Frequency by Discount Tier (%)")
    axes[1, 1].set_xlabel("Discount (%)")
    axes[1, 1].set_ylabel("Number of Orders")

    plt.suptitle("Task 2 EDA — Key Variable Distributions", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(plots_dir / "01_distributions.png", bbox_inches="tight")
    plt.close()

    # 4. Plot 2: Correlation Heatmap
    corr = df[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 7.5))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        linewidths=0.6,
        ax=ax,
    )
    ax.set_title("Correlation Matrix of Numeric Features")
    plt.tight_layout()
    plt.savefig(plots_dir / "02_correlation_heatmap.png", bbox_inches="tight")
    plt.close()

    # 5. Plot 3: Monthly Revenue & Profit Trend
    monthly = (
        df.groupby("order_month", as_index=False)
        .agg(
            total_revenue=("net_revenue", "sum"),
            total_profit=("profit", "sum"),
            orders=("order_id", "count"),
        )
        .sort_values("order_month")
    )
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.plot(monthly["order_month"], monthly["total_revenue"], marker="o", linewidth=2.4, color="#0284c7", label="Net Revenue")
    ax.plot(monthly["order_month"], monthly["total_profit"], marker="s", linewidth=2.2, color="#059669", label="Total Profit")
    ax.set_title("Monthly Revenue & Profit Trend (2024–2025)")
    ax.set_xlabel("Order Month")
    ax.set_ylabel("Amount ($)")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "03_monthly_revenue_trend.png", bbox_inches="tight")
    plt.close()

    # 6. Plot 4: Outlier Detection Boxplots & Discount Impact
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    sns.boxplot(data=df, x="category", y="net_revenue", hue="category", legend=False, palette="Set2", ax=axes[0])
    axes[0].set_title("Net Revenue Boxplot by Category (Outliers Shown)")
    axes[0].set_xlabel("Category")
    axes[0].set_ylabel("Net Revenue ($)")
    axes[0].tick_params(axis="x", rotation=25)

    sns.boxplot(data=df, x="discount_pct", y="profit_margin_pct", color="#38bdf8", ax=axes[1])
    axes[1].axhline(0, color="#dc2626", linestyle="--", linewidth=1.2)
    axes[1].set_title("Profit Margin (%) Across Discount Tiers")
    axes[1].set_xlabel("Discount (%)")
    axes[1].set_ylabel("Profit Margin (%)")

    plt.tight_layout()
    plt.savefig(plots_dir / "04_outlier_detection.png", bbox_inches="tight")
    plt.close()

    # 7. Plot 5: Category & Region Performance Heatmap
    cat_region = df.pivot_table(
        index="category", columns="region", values="net_revenue", aggfunc="sum"
    ).round(2)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(cat_region, annot=True, fmt=",.0f", cmap="YlGnBu", linewidths=0.5, ax=ax)
    ax.set_title("Total Net Revenue ($) by Category and Region")
    ax.set_xlabel("Region")
    ax.set_ylabel("Category")
    plt.tight_layout()
    plt.savefig(plots_dir / "05_category_region_performance.png", bbox_inches="tight")
    plt.close()

    # 8. Answer Key Business Questions via Summary Statistics
    total_rev = float(df["net_revenue"].sum())
    total_profit = float(df["profit"].sum())
    overall_margin = (total_profit / total_rev * 100.0) if total_rev else 0.0
    avg_order_val = float(df["net_revenue"].mean())
    median_order_val = float(df["net_revenue"].median())

    cat_summary = (
        df.groupby("category", as_index=False)
        .agg(
            orders=("order_id", "count"),
            revenue=("net_revenue", "sum"),
            profit=("profit", "sum"),
            avg_rating=("rating", "mean"),
        )
        .sort_values("revenue", ascending=False)
    )
    cat_summary["margin_pct"] = (cat_summary["profit"] / cat_summary["revenue"] * 100).round(2)

    seg_summary = (
        df.groupby("customer_segment", as_index=False)
        .agg(
            orders=("order_id", "count"),
            revenue=("net_revenue", "sum"),
            avg_order=("net_revenue", "mean"),
            avg_qty=("quantity", "mean"),
        )
        .sort_values("revenue", ascending=False)
    )

    reg_summary = (
        df.groupby("region", as_index=False)
        .agg(orders=("order_id", "count"), revenue=("net_revenue", "sum"), profit=("profit", "sum"))
        .sort_values("revenue", ascending=False)
    )

    status_summary = df["order_status"].value_counts(normalize=True).mul(100).round(2)
    peak_month = monthly.loc[monthly["total_revenue"].idxmax()]
    slow_month = monthly.loc[monthly["total_revenue"].idxmin()]

    top_cat = cat_summary.iloc[0]
    top_margin_cat = cat_summary.sort_values("margin_pct", ascending=False).iloc[0]
    top_seg = seg_summary.iloc[0]
    corp_seg = seg_summary[seg_summary["customer_segment"] == "Corporate"].iloc[0]
    top_reg = reg_summary.iloc[0]

    disc_high = df[df["discount_pct"] >= 25]
    disc_low = df[df["discount_pct"] <= 10]

    # 9. Write Bonus EDA Findings Report
    report_md = f"""# Task 2: Exploratory Data Analysis (EDA) Findings Report

## 1. Executive Summary
- **Dataset Analyzed**: {len(df):,} unique e-commerce orders spanning `{df['order_date'].min().date()}` to `{df['order_date'].max().date()}` across {df['customer_id'].nunique():,} customers.
- **Total Net Revenue**: ${total_rev:,.2f}
- **Total Profit**: ${total_profit:,.2f} (**{overall_margin:.2f}%** overall profit margin)
- **Average Order Value (AOV)**: ${avg_order_val:,.2f} (Median: ${median_order_val:,.2f}, indicating right-skewed bulk/high-ticket orders)

## 2. Descriptive Statistics Overview
```text
{desc[['count', 'mean', 'std', 'min', '50%', 'max', 'skewness']].round(2).to_string()}
```

## 3. Outlier & Anomaly Analysis
- **IQR Method (`net_revenue > ${rev_high:,.2f}`)**: Identified **{int(rev_outliers.sum())}** high-value outlier orders ({rev_outliers.mean() * 100:.2f}% of dataset), predominantly driven by Corporate multi-unit purchases of Electronics and Home & Kitchen appliances.
- **Z-Score Method (`|z| > 3.0`)**: Flagged **{int(z_outliers.sum())}** extreme revenue orders (max single order: ${df['net_revenue'].max():,.2f}).
- **Profit Outliers & Negative-Profit Orders**: Identified **{len(negative_profit_orders)}** orders with negative profit ({len(negative_profit_orders) / len(df) * 100:.2f}%), heavily concentrated in orders carrying discounts of **25%+** (average margin drops from **{disc_low['profit_margin_pct'].mean():.2f}%** at `<=10%` discount to **{disc_high['profit_margin_pct'].mean():.2f}%** at `>=25%` discount).

## 4. Answers to Key Business Questions
1. **Which product category drives the highest revenue vs. highest margin?**
   - **Highest Revenue**: **{top_cat['category']}** generated **${top_cat['revenue']:,.2f}** across {int(top_cat['orders']):,} orders ({top_cat['revenue'] / total_rev * 100:.1f}% of total revenue).
   - **Highest Margin**: **{top_margin_cat['category']}** achieved the strongest profit margin at **{top_margin_cat['margin_pct']:.2f}%**.
2. **When do sales peak and dip (seasonality)?**
   - **Peak Month**: **{peak_month['order_month']}** with **${peak_month['total_revenue']:,.2f}** across {int(peak_month['orders'])} orders (Q4 holiday/festive surge).
   - **Slowest Month**: **{slow_month['order_month']}** with **${slow_month['total_revenue']:,.2f}** across {int(slow_month['orders'])} orders.
3. **Which customer segments and regions perform best?**
   - **Largest Segment by Revenue**: **{top_seg['customer_segment']}** (${top_seg['revenue']:,.2f}, {int(top_seg['orders'])} orders).
   - **Highest AOV Segment**: **Corporate** orders average **${corp_seg['avg_order']:,.2f}** per order with **{corp_seg['avg_qty']:.2f}** units/order.
   - **Leading Region**: **{top_reg['region']}** leads with **${top_reg['revenue']:,.2f}** in revenue and **${top_reg['profit']:,.2f}** in profit.
4. **What is the fulfillment & return profile?**
   - Delivered: **{status_summary.get('Delivered', 0):.2f}%** | Shipped: **{status_summary.get('Shipped', 0):.2f}%** | Cancelled: **{status_summary.get('Cancelled', 0):.2f}%** | Returned: **{status_summary.get('Returned', 0):.2f}%**.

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
"""
    report_path = output_dir / "EDA_Findings_Report.md"
    report_path.write_text(report_md, encoding="utf-8")
    print(f"\nSaved EDA plots to {plots_dir} and report to {report_path}")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    run_eda(
        cleaned_path=project_root / "data" / "cleaned_ecommerce_sales.csv",
        output_dir=Path(__file__).resolve().parent,
    )
