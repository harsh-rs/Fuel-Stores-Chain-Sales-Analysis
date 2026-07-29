"""
01_generate_dataset.py
-----------------------
Generates a fictitious retail sales dataset for a convenience/gas store chain
(modeled loosely on a Canadian Tire Gas+ style operation) to serve as the raw
data source for the analysis project.

The dataset intentionally includes realistic messiness (missing values,
duplicate rows, inconsistent text casing, a few negative/void transactions)
so the analysis script can demonstrate genuine data cleaning and validation
skills, not just charting.

Output: data/raw_sales_data.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

OUT_DIR = Path(__file__).parent / "data"
OUT_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Reference data
# ---------------------------------------------------------------------------
STORES = [
    ("ST01", "Saskatoon - Circle Dr"),
    ("ST02", "Saskatoon - 8th St"),
    ("ST03", "Saskatoon - Preston Ave"),
    ("ST04", "Warman - Central Ave"),
]

CATEGORIES = {
    "Fuel":            (1.35, 1.65),   # price per litre range
    "Snacks":          (1.50, 6.00),
    "Beverages":       (1.25, 4.50),
    "Automotive":      (5.00, 89.99),
    "Tobacco":         (14.00, 22.00),
    "Car Wash":        (9.00, 24.00),
    "Lottery":         (2.00, 50.00),
    "Grocery":         (1.00, 15.00),
}

PAYMENT_METHODS = ["Credit Card", "Debit Card", "Cash", "Mobile Pay"]
CUSTOMER_TYPES = ["Walk-in", "Loyalty Member", "Fleet Account"]

N_ROWS = 9000
date_range = pd.date_range("2024-01-01", "2025-12-31", freq="D")

records = []
txn_id = 100000

for _ in range(N_ROWS):
    txn_id += 1
    date = np.random.choice(date_range)
    date = pd.Timestamp(date)

    store_id, store_name = STORES[np.random.randint(len(STORES))]
    category = np.random.choice(
        list(CATEGORIES.keys()),
        p=[0.35, 0.15, 0.15, 0.06, 0.08, 0.06, 0.07, 0.08]
    )
    low, high = CATEGORIES[category]
    unit_price = round(np.random.uniform(low, high), 2)

    if category == "Fuel":
        quantity = round(np.random.uniform(10, 65), 1)   # litres
    else:
        quantity = np.random.randint(1, 6)

    revenue = round(unit_price * quantity, 2)

    discount_pct = np.random.choice([0, 0, 0, 0.05, 0.10, 0.15], p=[0.7, 0.05, 0.05, 0.08, 0.07, 0.05])
    discount_amt = round(revenue * discount_pct, 2)
    net_revenue = round(revenue - discount_amt, 2)

    payment = np.random.choice(PAYMENT_METHODS, p=[0.42, 0.33, 0.18, 0.07])
    customer_type = np.random.choice(CUSTOMER_TYPES, p=[0.55, 0.35, 0.10])

    records.append({
        "transaction_id": txn_id,
        "date": date,
        "store_id": store_id,
        "store_name": store_name,
        "category": category,
        "unit_price": unit_price,
        "quantity": quantity,
        "gross_revenue": revenue,
        "discount_pct": discount_pct,
        "discount_amt": discount_amt,
        "net_revenue": net_revenue,
        "payment_method": payment,
        "customer_type": customer_type,
    })

df = pd.DataFrame(records)

# ---------------------------------------------------------------------------
# Inject realistic "messiness" for the cleaning step of the analysis
# ---------------------------------------------------------------------------

# 1. Random missing values in a few columns
for col, frac in [("unit_price", 0.01), ("quantity", 0.008), ("payment_method", 0.015)]:
    idx = df.sample(frac=frac, random_state=1).index
    df.loc[idx, col] = np.nan

# 2. Inconsistent text casing / whitespace in categorical fields
mess_idx = df.sample(frac=0.05, random_state=2).index
df.loc[mess_idx, "category"] = df.loc[mess_idx, "category"].str.upper()
mess_idx2 = df.sample(frac=0.03, random_state=3).index
df.loc[mess_idx2, "payment_method"] = " " + df.loc[mess_idx2, "payment_method"].str.lower() + " "

# 3. A handful of duplicate rows (double-entered transactions)
dupes = df.sample(frac=0.01, random_state=4)
df = pd.concat([df, dupes], ignore_index=True)

# 4. A few void/negative transactions (refunds) - legitimate but need flagging
refund_idx = df.sample(frac=0.01, random_state=5).index
df.loc[refund_idx, "gross_revenue"] = -df.loc[refund_idx, "gross_revenue"]
df.loc[refund_idx, "net_revenue"] = -df.loc[refund_idx, "net_revenue"]

# 5. Shuffle rows so it's not in clean chronological order
df = df.sample(frac=1, random_state=6).reset_index(drop=True)

out_path = OUT_DIR / "raw_sales_data.csv"
df.to_csv(out_path, index=False)
print(f"Generated {len(df):,} rows -> {out_path}")
