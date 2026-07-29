"""
02_data_analysis.py
--------------------
Retail Sales Data Analysis Project
Author: Harsh Patel (portfolio project)

Demonstrates the core competencies listed on Harsh's resume using a single
end-to-end workflow:

  1. Data Cleaning & Validation      (pandas)
  2. Data Analysis & Reporting       (SQL via sqlite3, PL/SQL-style logic)
  3. Business Intelligence           (KPI calculation, trend/segment analysis)
  4. Dashboard-style Visualization   (matplotlib, saved as PNG "dashboard")
  5. Process Improvement insight     (written findings -> insights_report.md)

Run after 01_generate_dataset.py.
"""

import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

BASE = Path(__file__).parent
DATA_DIR = BASE / "data"
CHART_DIR = BASE / "charts"
CHART_DIR.mkdir(exist_ok=True)

plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["font.size"] = 10

# ===========================================================================
# STEP 1 — LOAD + CLEAN + VALIDATE  (data cleaning & validation competency)
# ===========================================================================
raw = pd.read_csv(DATA_DIR / "raw_sales_data.csv", parse_dates=["date"])
n_raw = len(raw)

log = []  # data-quality log, mirrors "records management" / reconciliation experience

df = raw.copy()

# 1a. Remove exact duplicate transactions
dupes = df.duplicated(subset=[c for c in df.columns if c != "transaction_id"]).sum()
df = df.drop_duplicates(subset=[c for c in df.columns if c != "transaction_id"])
log.append(f"Removed {dupes} duplicate transaction rows.")

# 1b. Standardize text fields (casing / whitespace)
df["category"] = df["category"].str.strip().str.title()
df["payment_method"] = df["payment_method"].str.strip().str.title()
log.append("Standardized casing/whitespace in 'category' and 'payment_method'.")

# 1c. Handle missing values
missing_before = df.isna().sum()
# Quantity/unit_price: impute with category median (defensible, documented business rule)
df["unit_price"] = df.groupby("category")["unit_price"].transform(lambda s: s.fillna(s.median()))
df["quantity"] = df.groupby("category")["quantity"].transform(lambda s: s.fillna(s.median()))
# Payment method: unknown -> explicit label rather than silent drop
df["payment_method"] = df["payment_method"].fillna("Unknown")
log.append(f"Imputed missing unit_price/quantity by category median; "
           f"filled {missing_before['payment_method']} missing payment methods as 'Unknown'.")

# 1d. Recompute revenue fields after imputation so they stay internally consistent
df["gross_revenue"] = (df["unit_price"] * df["quantity"] * np.sign(df["gross_revenue"].fillna(1))).round(2)
df["net_revenue"] = (df["gross_revenue"] * (1 - df["discount_pct"])).round(2)

# 1e. Flag refunds/voids instead of discarding (preserves reconciliation trail)
df["is_refund"] = df["gross_revenue"] < 0
log.append(f"Flagged {df['is_refund'].sum()} refund/void transactions (kept for reconciliation, "
           f"excluded from revenue KPIs).")

# 1f. Validate ranges
bad_rows = df[(df["quantity"] <= 0) | (df["unit_price"] <= 0)]
df = df.drop(bad_rows.index)
log.append(f"Dropped {len(bad_rows)} rows failing basic validation (non-positive price/quantity).")

df["month"] = df["date"].dt.to_period("M").astype(str)
df["day_of_week"] = df["date"].dt.day_name()

clean_path = DATA_DIR / "clean_sales_data.csv"
df.to_csv(clean_path, index=False)

print("=== DATA CLEANING LOG ===")
print(f"Raw rows: {n_raw:,} -> Clean rows: {len(df):,}")
for line in log:
    print(" -", line)
print()

# ===========================================================================
# STEP 2 — SQL ANALYSIS  (SQL / PL-SQL / Oracle-adjacent competency)
# ===========================================================================
# Load cleaned data into an in-memory relational database and answer business
# questions with SQL, the way Harsh's resume experience (SQL, PL/SQL, Oracle)
# would apply in a real analyst role.

conn = sqlite3.connect(":memory:")
df.to_sql("sales", conn, index=False, if_exists="replace")

sales_only = "WHERE is_refund = 0"  # reusable filter, analogous to a PL/SQL view

queries = {
    "Monthly net revenue": f"""
        SELECT month, ROUND(SUM(net_revenue), 2) AS net_revenue
        FROM sales {sales_only}
        GROUP BY month
        ORDER BY month;
    """,
    "Revenue by category": f"""
        SELECT category, ROUND(SUM(net_revenue), 2) AS net_revenue,
               COUNT(*) AS transactions
        FROM sales {sales_only}
        GROUP BY category
        ORDER BY net_revenue DESC;
    """,
    "Revenue by store": f"""
        SELECT store_name, ROUND(SUM(net_revenue), 2) AS net_revenue,
               ROUND(AVG(net_revenue), 2) AS avg_txn_value
        FROM sales {sales_only}
        GROUP BY store_name
        ORDER BY net_revenue DESC;
    """,
    "Top 5 days by revenue": f"""
        SELECT date, ROUND(SUM(net_revenue), 2) AS net_revenue
        FROM sales {sales_only}
        GROUP BY date
        ORDER BY net_revenue DESC
        LIMIT 5;
    """,
    "Loyalty vs walk-in avg basket": f"""
        SELECT customer_type, ROUND(AVG(net_revenue), 2) AS avg_txn_value,
               COUNT(*) AS transactions
        FROM sales {sales_only}
        GROUP BY customer_type
        ORDER BY avg_txn_value DESC;
    """,
    "Discount usage rate by category": f"""
        SELECT category,
               ROUND(100.0 * SUM(CASE WHEN discount_pct > 0 THEN 1 ELSE 0 END) / COUNT(*), 1) AS pct_discounted,
               ROUND(SUM(discount_amt), 2) AS total_discount_given
        FROM sales {sales_only}
        GROUP BY category
        ORDER BY total_discount_given DESC;
    """,
}

results = {name: pd.read_sql(q, conn) for name, q in queries.items()}

for name, res in results.items():
    print(f"--- {name} ---")
    print(res.to_string(index=False))
    print()

# ===========================================================================
# STEP 3 — KPI SUMMARY  (business intelligence competency)
# ===========================================================================
valid = df[~df["is_refund"]]
total_revenue = valid["net_revenue"].sum()
total_txns = len(valid)
avg_basket = valid["net_revenue"].mean()
refund_rate = df["is_refund"].mean() * 100
top_category = results["Revenue by category"].iloc[0]
top_store = results["Revenue by store"].iloc[0]
loyalty_avg = results["Loyalty vs walk-in avg basket"]
mom = results["Monthly net revenue"].copy()
mom["pct_change"] = mom["net_revenue"].pct_change() * 100

kpis = {
    "Total Net Revenue": f"${total_revenue:,.2f}",
    "Total Transactions": f"{total_txns:,}",
    "Average Basket Value": f"${avg_basket:,.2f}",
    "Refund/Void Rate": f"{refund_rate:.2f}%",
    "Top Category": f"{top_category['category']} (${top_category['net_revenue']:,.2f})",
    "Top Performing Store": f"{top_store['store_name']} (${top_store['net_revenue']:,.2f})",
}

print("=== KPI SUMMARY ===")
for k, v in kpis.items():
    print(f"{k}: {v}")

# ===========================================================================
# STEP 4 — DASHBOARD-STYLE VISUALIZATION  (Power BI / Excel dashboard analogue)
# ===========================================================================
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle("Retail Sales Performance Dashboard — Fictitious Store Chain (2024–2025)",
             fontsize=14, fontweight="bold")

# (a) Monthly revenue trend
ax = axes[0, 0]
ax.plot(mom["month"], mom["net_revenue"], marker="o", color="#1f6feb", linewidth=2)
ax.set_title("Monthly Net Revenue Trend")
ax.set_ylabel("Net Revenue ($)")
ax.tick_params(axis="x", rotation=90, labelsize=7)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
ax.grid(alpha=0.3)

# (b) Revenue by category
ax = axes[0, 1]
cat = results["Revenue by category"].sort_values("net_revenue")
ax.barh(cat["category"], cat["net_revenue"], color="#2ea043")
ax.set_title("Net Revenue by Category")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))

# (c) Revenue by store
ax = axes[1, 0]
st = results["Revenue by store"].sort_values("net_revenue")
ax.barh(st["store_name"], st["net_revenue"], color="#8957e5")
ax.set_title("Net Revenue by Store Location")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))

# (d) Avg basket value: customer type
ax = axes[1, 1]
ct = loyalty_avg.sort_values("avg_txn_value")
ax.barh(ct["customer_type"], ct["avg_txn_value"], color="#d29922")
ax.set_title("Average Basket Value by Customer Type")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))

plt.tight_layout(rect=[0, 0, 1, 0.96])
dash_path = CHART_DIR / "sales_dashboard.png"
plt.savefig(dash_path, dpi=150)
plt.close()

# Day-of-week traffic pattern (separate chart — operational insight)
fig, ax = plt.subplots(figsize=(8, 5))
dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
dow = valid.groupby("day_of_week")["net_revenue"].sum().reindex(dow_order)
ax.bar(dow.index, dow.values, color="#1f6feb")
ax.set_title("Total Net Revenue by Day of Week")
ax.set_ylabel("Net Revenue ($)")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
plt.xticks(rotation=30)
plt.tight_layout()
dow_path = CHART_DIR / "revenue_by_day_of_week.png"
plt.savefig(dow_path, dpi=150)
plt.close()

print(f"\nSaved dashboard -> {dash_path}")
print(f"Saved day-of-week chart -> {dow_path}")

conn.close()
