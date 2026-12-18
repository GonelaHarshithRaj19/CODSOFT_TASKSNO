# Task 1: Data Cleaning & Preprocessing Summary

## Dataset Overview
- **Raw file**: `raw_ecommerce_sales.csv` (1,560 rows x 17 columns)
- **Cleaned file**: `cleaned_ecommerce_sales.csv` (1,500 rows x 27 columns)
- **Total missing values remaining**: 0

## Issues Detected & Resolved
| Issue Type | Finding in Raw Data | Resolution Applied |
|---|---|---|
| Exact & Order ID Duplicates | 45 exact duplicates; 60 duplicate `order_id` records | Sorted by completeness and deduplicated on `order_id` (retained 1,500 unique orders) |
| Mixed Date Formats | Multiple formats (`YYYY-MM-DD`, `DD/MM/YYYY`, `MM-DD-YYYY`, `DD-Mon-YYYY`) | Parsed uniformly with `pd.to_datetime(..., format="mixed")` (0 unparseable dropped) |
| Dirty Currency Strings | `unit_price` contained `$` signs, commas, and spaces | Stripped non-numeric characters and cast to `float64`; imputed 28 nulls using product/category medians |
| Invalid Quantities | 14 rows had `<= 0` or word strings (`"two"`) | Mapped word strings to digits and replaced `<= 0` with segment median (`int64`) |
| Invalid/Missing Ages | 90 missing + 14 out-of-range (`<18` or `>90`) | Nullified out-of-range ages and imputed via segment median (`int64`) |
| Inconsistent Categories/Labels | Mixed case, whitespace, abbreviations (`Elec.`, `CC`, `COD`, `Canceled`, `N`/`S`) | Standardized canonical labels for `category`, `region`, `payment_method`, and `order_status` |
| Other Missing Values | `customer_name` (45), `region` (57), `payment_method` (47), `discount_pct` (75), `rating` (139) | Imputed via domain rules (`0%` discount, mode for region/payment, status-grouped median for ratings) |

## Engineered Features Added
- `gross_amount`, `discount_amount`, `net_revenue`, `profit_margin_pct`
- `order_year`, `order_month`, `order_month_num`, `order_quarter`, `day_of_week`
- `age_group` (`18-25`, `26-35`, `36-45`, `46-55`, `56+`)
