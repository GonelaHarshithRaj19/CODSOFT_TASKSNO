"""Task 1: Data Cleaning & Preprocessing (CodSoft Data Analytics Internship).

Loads `data/raw_ecommerce_sales.csv`, inspects structure and anomalies,
cleans duplicates, missing values, inconsistent labels, mixed dates, and
invalid numeric values, engineers analytical features, and exports
`data/cleaned_ecommerce_sales.csv` plus `cleaning_summary.md`.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


CATEGORY_MAP = {
    "electronics": "Electronics",
    "elec.": "Electronics",
    "home & kitchen": "Home & Kitchen",
    "home and kitchen": "Home & Kitchen",
    "clothing": "Clothing",
    "apparel": "Clothing",
    "beauty & personal care": "Beauty & Personal Care",
    "beauty": "Beauty & Personal Care",
    "books & stationery": "Books & Stationery",
    "books": "Books & Stationery",
    "sports & outdoors": "Sports & Outdoors",
    "sports": "Sports & Outdoors",
}

REGION_MAP = {
    "north": "North",
    "n": "North",
    "south": "South",
    "s": "South",
    "east": "East",
    "e": "East",
    "west": "West",
    "w": "West",
}

PAYMENT_MAP = {
    "credit card": "Credit Card",
    "credit_card": "Credit Card",
    "cc": "Credit Card",
    "upi": "UPI",
    "debit card": "Debit Card",
    "dc": "Debit Card",
    "net banking": "Net Banking",
    "netbanking": "Net Banking",
    "cash on delivery": "Cash on Delivery",
    "cod": "Cash on Delivery",
}

STATUS_MAP = {
    "delivered": "Delivered",
    "shipped": "Shipped",
    "cancelled": "Cancelled",
    "canceled": "Cancelled",
    "returned": "Returned",
}

WORD_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}


def standardize_series(series: pd.Series, mapping: dict[str, str]) -> pd.Series:
    """Trim, lowercase, and map messy categorical strings to canonical labels."""
    cleaned = series.astype("string").str.strip().str.lower()
    return cleaned.map(mapping).fillna(series.astype("string").str.strip().str.title())


def clean_dataset(raw_path: Path, cleaned_path: Path, summary_path: Path) -> pd.DataFrame:
    """Run full inspection, cleaning, feature engineering, and export."""
    df_raw = pd.read_csv(raw_path)

    # 1. Inspect initial structure & data quality issues
    initial_shape = df_raw.shape
    exact_dups = int(df_raw.duplicated().sum())
    order_id_dups = int(df_raw.duplicated(subset=["order_id"]).sum())
    missing_before = df_raw.isna().sum()

    print("=== TASK 1: RAW DATASET INSPECTION ===")
    print(f"Initial shape: {initial_shape[0]} rows x {initial_shape[1]} columns")
    print(f"Exact duplicate rows: {exact_dups}")
    print(f"Duplicate order_id rows: {order_id_dups}")
    print("\nMissing values before cleaning:")
    print(missing_before[missing_before > 0])

    df = df_raw.copy()

    # 2. Remove exact duplicates and duplicate order_ids (keep record with fewest nulls)
    df["_null_count"] = df.isna().sum(axis=1)
    df = (
        df.sort_values(["order_id", "_null_count"])
        .drop_duplicates(subset=["order_id"], keep="first")
        .drop(columns=["_null_count"])
        .reset_index(drop=True)
    )
    rows_after_dedup = len(df)

    # 3. Clean text fields & standardize categorical labels
    df["customer_name"] = (
        df["customer_name"]
        .astype("string")
        .str.strip()
        .str.title()
        .fillna("Unknown Customer")
    )
    df["customer_email"] = (
        df["customer_email"]
        .astype("string")
        .str.strip()
        .str.lower()
    )
    # Reconstruct missing emails cleanly when customer_id is known
    missing_email_mask = df["customer_email"].isna() | ~df["customer_email"].str.contains("@", na=False)
    df.loc[missing_email_mask, "customer_email"] = (
        df.loc[missing_email_mask, "customer_id"].str.lower() + "@customer.example.com"
    )

    df["category"] = standardize_series(df["category"], CATEGORY_MAP)
    df["region"] = standardize_series(df["region"], REGION_MAP)
    df["payment_method"] = standardize_series(df["payment_method"], PAYMENT_MAP)
    df["order_status"] = standardize_series(df["order_status"], STATUS_MAP)
    df["customer_segment"] = df["customer_segment"].astype("string").str.strip().str.title()
    df["product_name"] = df["product_name"].astype("string").str.strip()

    # Fill missing region/payment_method with mode
    df["region"] = df["region"].fillna(df["region"].mode().iloc[0])
    df["payment_method"] = df["payment_method"].fillna(df["payment_method"].mode().iloc[0])

    # 4. Correct data types: dates, currency strings, quantities, ages, discounts, ratings
    df["order_date"] = pd.to_datetime(df["order_date"], format="mixed", dayfirst=False, errors="coerce")
    invalid_dates = int(df["order_date"].isna().sum())
    df = df.dropna(subset=["order_date"]).reset_index(drop=True)

    # Clean currency symbols & commas from unit_price
    df["unit_price"] = (
        df["unit_price"]
        .astype("string")
        .str.replace(r"[^0-9.\-]", "", regex=True)
    )
    df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce")
    # Impute missing unit_price using product-level median, then category median
    df["unit_price"] = df["unit_price"].fillna(
        df.groupby("product_name")["unit_price"].transform("median")
    )
    df["unit_price"] = df["unit_price"].fillna(
        df.groupby("category")["unit_price"].transform("median")
    ).round(2)

    # Clean quantity (convert word numbers, fix <= 0 anomalies)
    qty_str = df["quantity"].astype("string").str.strip().str.lower().replace(WORD_NUMBERS)
    df["quantity"] = pd.to_numeric(qty_str, errors="coerce")
    invalid_qty_count = int((df["quantity"].isna() | (df["quantity"] <= 0)).sum())
    df.loc[df["quantity"] <= 0, "quantity"] = np.nan
    df["quantity"] = (
        df["quantity"]
        .fillna(df.groupby("customer_segment")["quantity"].transform("median"))
        .round()
        .astype(int)
    )

    # Clean customer_age (valid adult range 18..90; replace impossible values with segment median)
    df["customer_age"] = pd.to_numeric(df["customer_age"], errors="coerce")
    invalid_age_count = int(
        ((df["customer_age"] < 18) | (df["customer_age"] > 90)).sum()
    )
    df.loc[(df["customer_age"] < 18) | (df["customer_age"] > 90), "customer_age"] = np.nan
    df["customer_age"] = (
        df["customer_age"]
        .fillna(df.groupby("customer_segment")["customer_age"].transform("median"))
        .round()
        .astype(int)
    )

    # Clean discount_pct & rating
    df["discount_pct"] = pd.to_numeric(df["discount_pct"], errors="coerce").fillna(0.0).clip(0, 80)
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["rating"] = (
        df["rating"]
        .fillna(df.groupby("order_status")["rating"].transform("median"))
        .round(1)
        .clip(1.0, 5.0)
    )
    df["profit"] = pd.to_numeric(df["profit"], errors="coerce").round(2)

    # 5. Feature engineering for downstream EDA & Dashboard
    df["gross_amount"] = (df["unit_price"] * df["quantity"]).round(2)
    df["discount_amount"] = (df["gross_amount"] * (df["discount_pct"] / 100.0)).round(2)
    df["net_revenue"] = (df["gross_amount"] - df["discount_amount"]).round(2)
    df["profit_margin_pct"] = np.where(
        df["net_revenue"] > 0,
        (df["profit"] / df["net_revenue"] * 100.0).round(2),
        0.0,
    )

    df["order_year"] = df["order_date"].dt.year
    df["order_month"] = df["order_date"].dt.to_period("M").astype(str)
    df["order_month_num"] = df["order_date"].dt.month
    df["order_quarter"] = df["order_date"].dt.to_period("Q").astype(str)
    df["day_of_week"] = df["order_date"].dt.day_name()
    df["age_group"] = pd.cut(
        df["customer_age"],
        bins=[17, 25, 35, 45, 55, 95],
        labels=["18-25", "26-35", "36-45", "46-55", "56+"],
    ).astype(str)

    df = df.sort_values("order_date").reset_index(drop=True)

    # 6. Export cleaned dataset (Bonus requirement)
    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cleaned_path, index=False)

    missing_after = int(df.isna().sum().sum())
    print("\n=== CLEANING COMPLETE ===")
    print(f"Final shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Remaining missing values: {missing_after}")
    print(f"Saved cleaned CSV to: {cleaned_path}")

    # 7. Write concise Markdown summary
    summary_md = f"""# Task 1: Data Cleaning & Preprocessing Summary

## Dataset Overview
- **Raw file**: `{raw_path.name}` ({initial_shape[0]:,} rows x {initial_shape[1]} columns)
- **Cleaned file**: `{cleaned_path.name}` ({df.shape[0]:,} rows x {df.shape[1]} columns)
- **Total missing values remaining**: {missing_after}

## Issues Detected & Resolved
| Issue Type | Finding in Raw Data | Resolution Applied |
|---|---|---|
| Exact & Order ID Duplicates | {exact_dups} exact duplicates; {order_id_dups} duplicate `order_id` records | Sorted by completeness and deduplicated on `order_id` (retained {rows_after_dedup:,} unique orders) |
| Mixed Date Formats | Multiple formats (`YYYY-MM-DD`, `DD/MM/YYYY`, `MM-DD-YYYY`, `DD-Mon-YYYY`) | Parsed uniformly with `pd.to_datetime(..., format="mixed")` ({invalid_dates} unparseable dropped) |
| Dirty Currency Strings | `unit_price` contained `$` signs, commas, and spaces | Stripped non-numeric characters and cast to `float64`; imputed {int(missing_before['unit_price'])} nulls using product/category medians |
| Invalid Quantities | {invalid_qty_count} rows had `<= 0` or word strings (`"two"`) | Mapped word strings to digits and replaced `<= 0` with segment median (`int64`) |
| Invalid/Missing Ages | {int(missing_before['customer_age'])} missing + {invalid_age_count} out-of-range (`<18` or `>90`) | Nullified out-of-range ages and imputed via segment median (`int64`) |
| Inconsistent Categories/Labels | Mixed case, whitespace, abbreviations (`Elec.`, `CC`, `COD`, `Canceled`, `N`/`S`) | Standardized canonical labels for `category`, `region`, `payment_method`, and `order_status` |
| Other Missing Values | `customer_name` ({int(missing_before['customer_name'])}), `region` ({int(missing_before['region'])}), `payment_method` ({int(missing_before['payment_method'])}), `discount_pct` ({int(missing_before['discount_pct'])}), `rating` ({int(missing_before['rating'])}) | Imputed via domain rules (`0%` discount, mode for region/payment, status-grouped median for ratings) |

## Engineered Features Added
- `gross_amount`, `discount_amount`, `net_revenue`, `profit_margin_pct`
- `order_year`, `order_month`, `order_month_num`, `order_quarter`, `day_of_week`
- `age_group` (`18-25`, `26-35`, `36-45`, `46-55`, `56+`)
"""
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(summary_md, encoding="utf-8")
    return df


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    clean_dataset(
        raw_path=project_root / "data" / "raw_ecommerce_sales.csv",
        cleaned_path=project_root / "data" / "cleaned_ecommerce_sales.csv",
        summary_path=Path(__file__).resolve().parent / "cleaning_summary.md",
    )
