"""Generate a realistic messy e-commerce sales dataset for CodSoft Data Analytics tasks.

Produces `raw_ecommerce_sales.csv` with intentional data-quality issues
(missing values, duplicates, mixed date formats, currency strings, inconsistent
category/region/payment labels, invalid ages/quantities) alongside realistic
seasonal trends, customer segments, and discount-profit dynamics.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


PRODUCTS: dict[str, list[tuple[str, float, float]]] = {
    "Electronics": [
        ("Wireless Noise-Canceling Headphones", 149.99, 0.34),
        ("4K Ultra HD Monitor 27-inch", 329.00, 0.28),
        ("Mechanical Gaming Keyboard", 89.50, 0.40),
        ("Smart Fitness Watch", 199.00, 0.32),
        ("Portable SSD 1TB", 109.99, 0.30),
        ("Bluetooth Soundbar", 129.00, 0.35),
    ],
    "Clothing": [
        ("Classic Denim Jacket", 64.99, 0.48),
        ("Organic Cotton Polo Shirt", 34.50, 0.52),
        ("Running Sneakers Pro", 94.00, 0.42),
        ("Winter Wool Overcoat", 139.00, 0.45),
        ("Athleisure Hoodie", 49.99, 0.50),
    ],
    "Home & Kitchen": [
        ("Stainless Steel Air Fryer 5L", 119.00, 0.36),
        ("Espresso Coffee Maker", 189.00, 0.33),
        ("Memory Foam Ergonomic Pillow", 42.00, 0.55),
        ("Non-Stick Cookware Set", 145.00, 0.38),
        ("HEPA Air Purifier", 165.00, 0.35),
    ],
    "Beauty & Personal Care": [
        ("Vitamin C Brightening Serum", 28.99, 0.62),
        ("Ionic Hair Dryer", 74.00, 0.44),
        ("Hydrating Ceramide Moisturizer", 24.50, 0.60),
        ("Electric Sonic Toothbrush", 59.99, 0.46),
    ],
    "Books & Stationery": [
        ("Data Science Handbook", 44.00, 0.45),
        ("Fountain Pen Gift Set", 36.00, 0.52),
        ("Hardcover Leather Journal", 22.00, 0.58),
        ("Python for Analytics", 49.50, 0.44),
    ],
    "Sports & Outdoors": [
        ("Adjustable Dumbbell Pair", 159.00, 0.32),
        ("Non-Slip Yoga Mat 6mm", 32.00, 0.54),
        ("Insulated Hiking Backpack 35L", 84.00, 0.41),
        ("Carbon Trekking Poles", 58.00, 0.43),
    ],
}

REGIONS = ["North", "South", "East", "West"]
REGION_WEIGHTS = [0.30, 0.26, 0.22, 0.22]

SEGMENTS = ["Consumer", "Corporate", "Home Office"]
SEGMENT_WEIGHTS = [0.58, 0.24, 0.18]

PAYMENTS = ["Credit Card", "UPI", "Debit Card", "Net Banking", "Cash on Delivery"]
PAYMENT_WEIGHTS = [0.34, 0.28, 0.18, 0.12, 0.08]

FIRST_NAMES = [
    "Aarav", "Ananya", "Rohan", "Priya", "Vikram", "Sneha", "Kabir", "Meera",
    "Arjun", "Divya", "Siddharth", "Neha", "Karan", "Ishita", "Rahul", "Pooja",
    "Aditya", "Riya", "Nikhil", "Kavya", "Dev", "Tanvi", "Harsh", "Shreya",
]
LAST_NAMES = [
    "Sharma", "Patel", "Verma", "Nair", "Reddy", "Gupta", "Mehta", "Iyer",
    "Joshi", "Kapoor", "Rao", "Malhotra", "Singh", "Kulkarni", "Das", "Bhat",
]


def _pick_date(rng: np.random.Generator) -> pd.Timestamp:
    """Sample a date in 2024-2025 with realistic Q4 festive surge."""
    months = pd.date_range("2024-01-01", "2025-12-01", freq="MS")
    # Seasonal weights: Q4 (Oct, Nov, Dec) is significantly busier
    weights = np.array([
        0.75, 0.70, 0.85, 0.82, 0.88, 0.80, 0.84, 0.90, 1.00, 1.25, 1.45, 1.55,
        0.82, 0.78, 0.92, 0.88, 0.95, 0.88, 0.94, 1.02, 1.10, 1.38, 1.60, 1.68,
    ])
    weights = weights / weights.sum()
    month_start = pd.Timestamp(rng.choice(months, p=weights))
    days_in_month = month_start.days_in_month
    day_offset = int(rng.integers(0, days_in_month))
    return month_start + pd.Timedelta(days=day_offset)


def generate_raw_dataset(output_path: Path, n_base: int = 1500, seed: int = 42) -> pd.DataFrame:
    """Generate messy e-commerce sales records and write them to CSV."""
    rng = np.random.default_rng(seed)

    # Create a pool of ~420 repeat customers
    n_customers = 420
    customers = []
    for cid in range(1, n_customers + 1):
        fname = rng.choice(FIRST_NAMES)
        lname = rng.choice(LAST_NAMES)
        name = f"{fname} {lname}"
        email = f"{fname.lower()}.{lname.lower()}{cid}@example.com"
        age = int(np.clip(rng.normal(34, 10), 18, 72))
        region = rng.choice(REGIONS, p=REGION_WEIGHTS)
        segment = rng.choice(SEGMENTS, p=SEGMENT_WEIGHTS)
        customers.append((f"CUST-{1000 + cid}", name, email, age, region, segment))

    categories = list(PRODUCTS.keys())
    category_weights = [0.26, 0.22, 0.20, 0.13, 0.09, 0.10]

    rows: list[dict] = []
    for idx in range(1, n_base + 1):
        cust_id, cust_name, email, age, region, segment = customers[int(rng.integers(0, n_customers))]
        cat = str(rng.choice(categories, p=category_weights))
        prod_list = PRODUCTS[cat]
        prod_name, base_price, base_margin = prod_list[int(rng.integers(0, len(prod_list)))]

        # Slight price variance around catalog price
        unit_price = round(base_price * float(rng.uniform(0.95, 1.06)), 2)

        # Corporate orders tend to have larger quantities (including occasional bulk outliers)
        if segment == "Corporate":
            qty = int(rng.choice([1, 2, 3, 4, 5, 8, 12, 15], p=[0.25, 0.22, 0.18, 0.14, 0.10, 0.05, 0.04, 0.02]))
        else:
            qty = int(rng.choice([1, 2, 3, 4, 5], p=[0.52, 0.26, 0.12, 0.06, 0.04]))

        # Discount depends slightly on season/segment
        order_dt = _pick_date(rng)
        if order_dt.month in (10, 11, 12):
            disc = float(rng.choice([0, 5, 10, 15, 20, 25, 30, 35], p=[0.12, 0.12, 0.22, 0.20, 0.15, 0.10, 0.06, 0.03]))
        else:
            disc = float(rng.choice([0, 5, 10, 15, 20, 25, 30], p=[0.32, 0.18, 0.22, 0.14, 0.08, 0.04, 0.02]))

        cost_per_unit = unit_price * (1.0 - base_margin)
        net_revenue = unit_price * qty * (1.0 - disc / 100.0)
        profit = round(net_revenue - (cost_per_unit * qty) + float(rng.normal(0, 2.5)), 2)

        payment = str(rng.choice(PAYMENTS, p=PAYMENT_WEIGHTS))
        status = str(rng.choice(["Delivered", "Shipped", "Cancelled", "Returned"], p=[0.78, 0.10, 0.07, 0.05]))
        rating = round(float(np.clip(rng.normal(4.2 if status == "Delivered" else 3.1, 0.65), 1.0, 5.0)), 1)

        rows.append({
            "order_id": f"ORD-{10000 + idx}",
            "order_date": order_dt.strftime("%Y-%m-%d"),
            "customer_id": cust_id,
            "customer_name": cust_name,
            "customer_email": email,
            "customer_age": age,
            "customer_segment": segment,
            "region": region,
            "category": cat,
            "product_name": prod_name,
            "unit_price": unit_price,
            "quantity": qty,
            "discount_pct": disc,
            "profit": profit,
            "payment_method": payment,
            "order_status": status,
            "rating": rating,
        })

    df = pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Inject realistic data-quality problems for Task 1 to detect & fix
    # ------------------------------------------------------------------
    df = df.astype(object)

    # 1. Mixed date formats
    date_formats = ["%d/%m/%Y", "%m-%d-%Y", "%Y/%m/%d", "%d-%b-%Y"]
    bad_date_idx = rng.choice(df.index, size=180, replace=False)
    for i in bad_date_idx:
        dt = pd.Timestamp(df.at[i, "order_date"])
        fmt = str(rng.choice(date_formats))
        df.at[i, "order_date"] = dt.strftime(fmt)

    # 2. Inconsistent category, region, payment, status casing & aliases
    cat_typos = {
        "Electronics": ["electronics", "  ELECTRONICS ", "Elec."],
        "Home & Kitchen": ["home & kitchen", "Home and Kitchen", "HOME & KITCHEN"],
        "Clothing": ["clothing", "Apparel", " CLOTHING "],
        "Beauty & Personal Care": ["beauty & personal care", "Beauty"],
        "Books & Stationery": ["books & stationery", "Books"],
        "Sports & Outdoors": ["sports & outdoors", "Sports"],
    }
    for i in rng.choice(df.index, size=140, replace=False):
        orig = df.at[i, "category"]
        df.at[i, "category"] = str(rng.choice(cat_typos[orig]))

    region_typos = {
        "North": ["north", "NORTH ", "N"],
        "South": ["south", " SOUTH", "S"],
        "East": ["east", "EAST", "E"],
        "West": ["west", "WEST ", "W"],
    }
    for i in rng.choice(df.index, size=110, replace=False):
        orig = df.at[i, "region"]
        df.at[i, "region"] = str(rng.choice(region_typos[orig]))

    payment_typos = {
        "Credit Card": ["credit card", "CC", "Credit_Card"],
        "UPI": ["upi", "Upi "],
        "Debit Card": ["debit card", "DC"],
        "Net Banking": ["net banking", "NetBanking"],
        "Cash on Delivery": ["COD", "cash on delivery"],
    }
    for i in rng.choice(df.index, size=100, replace=False):
        orig = df.at[i, "payment_method"]
        df.at[i, "payment_method"] = str(rng.choice(payment_typos[orig]))

    status_typos = {
        "Delivered": ["delivered", "DELIVERED "],
        "Shipped": ["shipped"],
        "Cancelled": ["Canceled", "cancelled"],
        "Returned": ["returned"],
    }
    for i in rng.choice(df.index, size=75, replace=False):
        orig = df.at[i, "order_status"]
        df.at[i, "order_status"] = str(rng.choice(status_typos[orig]))

    # 3. Currency formatting / strings in unit_price and string quantities
    for i in rng.choice(df.index, size=90, replace=False):
        val = float(df.at[i, "unit_price"])
        df.at[i, "unit_price"] = f"${val:,.2f}"

    # 4. Whitespace and uppercase in names/emails
    for i in rng.choice(df.index, size=60, replace=False):
        df.at[i, "customer_name"] = f"  {str(df.at[i, 'customer_name']).upper()}  "
        df.at[i, "customer_email"] = f" {str(df.at[i, 'customer_email']).upper()}"

    # 5. Missing values across multiple columns
    null_specs = [
        ("customer_name", 42),
        ("customer_age", 85),
        ("region", 55),
        ("payment_method", 45),
        ("discount_pct", 70),
        ("rating", 120),
        ("unit_price", 28),
        ("customer_email", 35),
    ]
    for col, count in null_specs:
        null_idx = rng.choice(df.index, size=count, replace=False)
        df.loc[null_idx, col] = np.nan

    # 6. Invalid numeric anomalies (impossible ages, negative/zero quantities)
    age_candidates = df[df["customer_age"].notna()].index
    for i in rng.choice(age_candidates, size=14, replace=False):
        df.at[i, "customer_age"] = int(rng.choice([-4, 0, 5, 132, 148]))

    qty_candidates = df.index
    for i in rng.choice(qty_candidates, size=16, replace=False):
        df.at[i, "quantity"] = rng.choice([-1, -2, 0, "two"])

    # 7. Exact duplicate rows + duplicate order_id rows
    exact_dups = df.sample(n=45, random_state=seed)
    near_dups = df.sample(n=15, random_state=seed + 1).copy()
    near_dups["rating"] = np.nan
    df_dirty = pd.concat([df, exact_dups, near_dups], ignore_index=True)

    # Shuffle row order so duplicates are scattered naturally
    df_dirty = df_dirty.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_dirty.to_csv(output_path, index=False)
    print(f"Generated raw dataset at {output_path} with shape {df_dirty.shape}")
    return df_dirty


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "raw_ecommerce_sales.csv"
    generate_raw_dataset(out)
