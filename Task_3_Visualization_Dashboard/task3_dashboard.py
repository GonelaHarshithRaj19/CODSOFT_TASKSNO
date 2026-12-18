"""Task 3: Data Visualization Dashboard (CodSoft Data Analytics Internship).

Generates customized Matplotlib/Seaborn charts (Bar, Line, Pie, Histogram,
Scatter) in `charts/` and builds a self-contained interactive Plotly HTML
dashboard (`interactive_dashboard.html`) with KPI cards and hoverable charts.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import seaborn as sns


PALETTE = ["#0f4c81", "#0284c7", "#14b8a6", "#f59e0b", "#ef4444", "#8b5cf6"]
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["axes.titleweight"] = "bold"


def build_static_charts(df: pd.DataFrame, charts_dir: Path) -> None:
    """Create customized Bar, Line, Pie, Histogram, and Scatter charts."""
    charts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Bar Chart: Net Revenue & Profit by Category
    cat_agg = (
        df.groupby("category", as_index=False)
        .agg(net_revenue=("net_revenue", "sum"), profit=("profit", "sum"))
        .sort_values("net_revenue", ascending=False)
    )
    x = np.arange(len(cat_agg))
    width = 0.38
    fig, ax = plt.subplots(figsize=(11, 6))
    bars1 = ax.bar(x - width / 2, cat_agg["net_revenue"], width, label="Net Revenue ($)", color="#0284c7")
    bars2 = ax.bar(x + width / 2, cat_agg["profit"], width, label="Total Profit ($)", color="#14b8a6")
    ax.set_title("Revenue vs. Profit Across Product Categories", fontsize=14, pad=12)
    ax.set_xlabel("Product Category", fontsize=11)
    ax.set_ylabel("Amount (USD)", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(cat_agg["category"], rotation=20, ha="right")
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    ax.legend(frameon=True)
    for bar in bars1:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 800,
            f"${bar.get_height():,.0f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#0f172a",
        )
    for bar in bars2:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 800,
            f"${bar.get_height():,.0f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#0f172a",
        )
    plt.tight_layout()
    plt.savefig(charts_dir / "bar_revenue_by_category.png", bbox_inches="tight")
    plt.close()

    # 2. Line Chart: Monthly Revenue Trend by Customer Segment
    seg_monthly = (
        df.groupby(["order_month", "customer_segment"], as_index=False)["net_revenue"]
        .sum()
        .sort_values("order_month")
    )
    fig, ax = plt.subplots(figsize=(12.5, 5.8))
    seg_colors = {"Consumer": "#0284c7", "Corporate": "#0f4c81", "Home Office": "#f59e0b"}
    for seg, grp in seg_monthly.groupby("customer_segment"):
        ax.plot(
            grp["order_month"],
            grp["net_revenue"],
            marker="o",
            linewidth=2.3,
            label=seg,
            color=seg_colors.get(seg, "#64748b"),
        )
    ax.set_title("Monthly Net Revenue Trend by Customer Segment (2024–2025)", fontsize=14, pad=12)
    ax.set_xlabel("Month", fontsize=11)
    ax.set_ylabel("Net Revenue (USD)", fontsize=11)
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    ax.tick_params(axis="x", rotation=45)
    ax.legend(title="Customer Segment", frameon=True)
    plt.tight_layout()
    plt.savefig(charts_dir / "line_monthly_sales_trend.png", bbox_inches="tight")
    plt.close()

    # 3. Pie Chart: Order Share by Payment Method
    pay_counts = df["payment_method"].value_counts()
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    wedges, texts, autotexts = ax.pie(
        pay_counts.values,
        labels=pay_counts.index,
        autopct="%1.1f%%",
        startangle=140,
        colors=PALETTE[: len(pay_counts)],
        pctdistance=0.78,
        wedgeprops={"edgecolor": "white", "linewidth": 2},
    )
    for autotext in autotexts:
        autotext.set_color("white")
        autotext.set_fontweight("bold")
        autotext.set_fontsize(9.5)
    centre_circle = plt.Circle((0, 0), 0.52, fc="white")
    ax.add_artist(centre_circle)
    ax.set_title("Order Distribution by Payment Method", fontsize=14, pad=14)
    ax.legend(
        wedges,
        [f"{k} ({v:,} orders)" for k, v in pay_counts.items()],
        title="Payment Methods",
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
    )
    plt.tight_layout()
    plt.savefig(charts_dir / "pie_payment_share.png", bbox_inches="tight")
    plt.close()

    # 4. Histogram: Net Order Value Distribution
    mean_val = float(df["net_revenue"].mean())
    median_val = float(df["net_revenue"].median())
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    sns.histplot(
        df["net_revenue"],
        bins=36,
        kde=True,
        color="#0284c7",
        edgecolor="white",
        alpha=0.82,
        ax=ax,
    )
    ax.axvline(mean_val, color="#ef4444", linestyle="--", linewidth=2, label=f"Mean (${mean_val:,.2f})")
    ax.axvline(median_val, color="#14b8a6", linestyle="-.", linewidth=2, label=f"Median (${median_val:,.2f})")
    ax.set_title("Distribution of Order Net Revenue (Histogram + KDE)", fontsize=14, pad=12)
    ax.set_xlabel("Order Net Revenue (USD)", fontsize=11)
    ax.set_ylabel("Order Count", fontsize=11)
    ax.xaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    ax.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(charts_dir / "histogram_order_value.png", bbox_inches="tight")
    plt.close()

    # 5. Scatter Plot: Discount (%) vs. Profit Margin (%)
    fig, ax = plt.subplots(figsize=(11, 6.2))
    # Add tiny horizontal jitter so discrete discount tiers remain easy to inspect
    rng = np.random.default_rng(7)
    jittered_disc = df["discount_pct"] + rng.uniform(-0.8, 0.8, size=len(df))
    categories = sorted(df["category"].unique())
    for idx, cat in enumerate(categories):
        sub = df[df["category"] == cat]
        sub_x = jittered_disc[sub.index]
        ax.scatter(
            sub_x,
            sub["profit_margin_pct"],
            s=sub["quantity"] * 18 + 20,
            alpha=0.65,
            color=PALETTE[idx % len(PALETTE)],
            edgecolors="white",
            linewidth=0.5,
            label=cat,
        )
    ax.axhline(0, color="#dc2626", linestyle="--", linewidth=1.4, label="Break-even (0% Margin)")
    ax.set_title("Impact of Discount Percentage on Profit Margin (Sized by Quantity)", fontsize=13.5, pad=12)
    ax.set_xlabel("Discount Percentage (%)", fontsize=11)
    ax.set_ylabel("Profit Margin (%)", fontsize=11)
    ax.legend(title="Category (Bubble Size = Qty)", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(charts_dir / "scatter_discount_vs_profit.png", bbox_inches="tight")
    plt.close()


def build_interactive_dashboard(df: pd.DataFrame, html_path: Path) -> None:
    """Create a self-contained interactive Plotly HTML dashboard with KPI cards."""
    total_revenue = float(df["net_revenue"].sum())
    total_profit = float(df["profit"].sum())
    profit_margin = (total_profit / total_revenue * 100.0) if total_revenue else 0.0
    total_orders = int(len(df))
    avg_order_value = float(df["net_revenue"].mean())
    avg_rating = float(df["rating"].mean())

    # Chart 1: Interactive Bar Chart (Category Revenue & Profit)
    cat_agg = (
        df.groupby("category", as_index=False)
        .agg(net_revenue=("net_revenue", "sum"), profit=("profit", "sum"), orders=("order_id", "count"))
        .sort_values("net_revenue", ascending=False)
    )
    fig_bar = go.Figure(
        data=[
            go.Bar(
                name="Net Revenue",
                x=cat_agg["category"],
                y=cat_agg["net_revenue"],
                marker_color="#0284c7",
                hovertemplate="<b>%{x}</b><br>Net Revenue: $%{y:,.2f}<extra></extra>",
            ),
            go.Bar(
                name="Total Profit",
                x=cat_agg["category"],
                y=cat_agg["profit"],
                marker_color="#14b8a6",
                hovertemplate="<b>%{x}</b><br>Total Profit: $%{y:,.2f}<extra></extra>",
            ),
        ]
    )
    fig_bar.update_layout(
        title="Revenue & Profit by Category",
        barmode="group",
        template="plotly_white",
        height=390,
        margin=dict(l=40, r=20, t=50, b=60),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    # Chart 2: Interactive Line Chart (Monthly Trend with Range Slider)
    monthly = (
        df.groupby("order_month", as_index=False)
        .agg(net_revenue=("net_revenue", "sum"), profit=("profit", "sum"), orders=("order_id", "count"))
        .sort_values("order_month")
    )
    fig_line = go.Figure()
    fig_line.add_trace(
        go.Scatter(
            x=monthly["order_month"],
            y=monthly["net_revenue"],
            mode="lines+markers",
            name="Net Revenue",
            line=dict(color="#0f4c81", width=3),
            hovertemplate="<b>%{x}</b><br>Revenue: $%{y:,.2f}<extra></extra>",
        )
    )
    fig_line.add_trace(
        go.Scatter(
            x=monthly["order_month"],
            y=monthly["profit"],
            mode="lines+markers",
            name="Profit",
            line=dict(color="#14b8a6", width=2.5),
            hovertemplate="<b>%{x}</b><br>Profit: $%{y:,.2f}<extra></extra>",
        )
    )
    fig_line.update_layout(
        title="Monthly Revenue & Profit Trajectory",
        template="plotly_white",
        height=390,
        margin=dict(l=40, r=20, t=50, b=50),
        xaxis=dict(rangeslider=dict(visible=True)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    # Chart 3: Interactive Pie/Donut Chart (Region & Payment Share)
    pay_agg = df.groupby("payment_method", as_index=False).agg(
        orders=("order_id", "count"), revenue=("net_revenue", "sum")
    )
    fig_pie = go.Figure(
        data=[
            go.Pie(
                labels=pay_agg["payment_method"],
                values=pay_agg["revenue"],
                hole=0.48,
                marker=dict(colors=PALETTE),
                textinfo="label+percent",
                hovertemplate="<b>%{label}</b><br>Revenue: $%{value:,.2f}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    fig_pie.update_layout(
        title="Revenue Share by Payment Method",
        template="plotly_white",
        height=390,
        margin=dict(l=20, r=20, t=50, b=30),
    )

    # Chart 4: Interactive Histogram (Order Value by Segment)
    fig_hist = go.Figure()
    seg_colors = {"Consumer": "#0284c7", "Corporate": "#0f4c81", "Home Office": "#f59e0b"}
    for seg in ["Consumer", "Corporate", "Home Office"]:
        sub = df[df["customer_segment"] == seg]
        fig_hist.add_trace(
            go.Histogram(
                x=sub["net_revenue"],
                name=seg,
                opacity=0.7,
                nbinsx=30,
                marker_color=seg_colors[seg],
            )
        )
    fig_hist.update_layout(
        title="Order Net Revenue Distribution by Customer Segment",
        barmode="overlay",
        xaxis_title="Net Revenue ($)",
        yaxis_title="Order Count",
        template="plotly_white",
        height=390,
        margin=dict(l=40, r=20, t=50, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    # Chart 5: Interactive Scatter Plot (Discount vs Profit Margin)
    fig_scatter = go.Figure()
    for idx, cat in enumerate(sorted(df["category"].unique())):
        sub = df[df["category"] == cat]
        fig_scatter.add_trace(
            go.Scatter(
                x=sub["discount_pct"],
                y=sub["profit_margin_pct"],
                mode="markers",
                name=cat,
                marker=dict(
                    size=sub["quantity"] * 3 + 6,
                    color=PALETTE[idx % len(PALETTE)],
                    opacity=0.72,
                    line=dict(width=0.6, color="white"),
                ),
                customdata=np.stack([sub["product_name"], sub["net_revenue"], sub["profit"]], axis=-1),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Discount: %{x}%<br>"
                    "Profit Margin: %{y:.1f}%<br>"
                    "Revenue: $%{customdata[1]:,.2f} | Profit: $%{customdata[2]:,.2f}<extra></extra>"
                ),
            )
        )
    fig_scatter.add_hline(y=0, line_dash="dash", line_color="#dc2626", annotation_text="Break-even (0%)")
    fig_scatter.update_layout(
        title="Discount (%) vs. Profit Margin (%) — Click Legend Items to Filter Categories",
        xaxis_title="Discount (%)",
        yaxis_title="Profit Margin (%)",
        template="plotly_white",
        height=440,
        margin=dict(l=40, r=20, t=55, b=50),
    )

    bar_html = pio.to_html(fig_bar, full_html=False, include_plotlyjs="cdn")
    line_html = pio.to_html(fig_line, full_html=False, include_plotlyjs=False)
    pie_html = pio.to_html(fig_pie, full_html=False, include_plotlyjs=False)
    hist_html = pio.to_html(fig_hist, full_html=False, include_plotlyjs=False)
    scatter_html = pio.to_html(fig_scatter, full_html=False, include_plotlyjs=False)

    dashboard_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>CodSoft Data Analytics — Interactive Sales Dashboard</title>
  <style>
    :root {{
      --bg: #f1f5f9;
      --card: #ffffff;
      --ink: #0f172a;
      --muted: #475569;
      --accent: #0f4c81;
      --accent-2: #0284c7;
      --border: #e2e8f0;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--ink);
      padding: 24px;
    }}
    .container {{ max-width: 1380px; margin: 0 auto; }}
    header {{
      background: linear-gradient(135deg, #0f172a 0%, #0f4c81 60%, #0284c7 100%);
      color: white;
      padding: 26px 30px;
      border-radius: 16px;
      margin-bottom: 22px;
      box-shadow: 0 10px 25px rgba(15, 23, 42, 0.14);
    }}
    header h1 {{ margin: 0 0 6px; font-size: 1.75rem; }}
    header p {{ margin: 0; opacity: 0.9; font-size: 0.96rem; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
      gap: 16px;
      margin-bottom: 22px;
    }}
    .kpi-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 18px 20px;
      box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }}
    .kpi-label {{ font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }}
    .kpi-value {{ font-size: 1.6rem; font-weight: 700; margin-top: 6px; color: var(--accent); }}
    .chart-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 18px;
    }}
    .chart-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 14px;
      box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }}
    .full-width {{ grid-column: 1 / -1; }}
    footer {{
      text-align: center;
      color: var(--muted);
      font-size: 0.85rem;
      margin-top: 24px;
    }}
    @media (max-width: 960px) {{
      .chart-grid {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>E-Commerce Sales &amp; Profitability Dashboard</h1>
      <p>CodSoft Data Analytics Internship — Task 3 Interactive Visualization Dashboard (2024–2025)</p>
    </header>

    <section class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Total Net Revenue</div>
        <div class="kpi-value">${total_revenue:,.2f}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Total Profit</div>
        <div class="kpi-value">${total_profit:,.2f}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Overall Profit Margin</div>
        <div class="kpi-value">{profit_margin:.2f}%</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Unique Orders</div>
        <div class="kpi-value">{total_orders:,}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Avg Order Value</div>
        <div class="kpi-value">${avg_order_value:,.2f}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Avg Customer Rating</div>
        <div class="kpi-value">{avg_rating:.2f} / 5.0</div>
      </div>
    </section>

    <section class="chart-grid">
      <div class="chart-card">{bar_html}</div>
      <div class="chart-card">{line_html}</div>
      <div class="chart-card">{pie_html}</div>
      <div class="chart-card">{hist_html}</div>
      <div class="chart-card full-width">{scatter_html}</div>
    </section>

    <footer>
      Built with Python, Pandas &amp; Plotly | CodSoft Data Analytics Internship (CODSOFT_TASKSNO)
    </footer>
  </div>
</body>
</html>
"""
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(dashboard_html, encoding="utf-8")


def run_dashboard(cleaned_path: Path, output_dir: Path) -> None:
    """Generate static charts and interactive HTML dashboard."""
    df = pd.read_csv(cleaned_path, parse_dates=["order_date"])
    charts_dir = output_dir / "charts"
    build_static_charts(df, charts_dir)
    html_path = output_dir / "interactive_dashboard.html"
    build_interactive_dashboard(df, html_path)
    print(f"Saved static charts to: {charts_dir}")
    print(f"Saved interactive dashboard to: {html_path}")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    run_dashboard(
        cleaned_path=project_root / "data" / "cleaned_ecommerce_sales.csv",
        output_dir=Path(__file__).resolve().parent,
    )
