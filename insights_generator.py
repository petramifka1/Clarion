# pip install kagglehub pandas

import json
import os
import pandas as pd
import kagglehub

print("Locating dataset...")
dataset_path = kagglehub.dataset_download("shriyashjagtap/fraudulent-e-commerce-transactions")
csv_path = os.path.join(dataset_path, "Fraudulent_E-Commerce_Transaction_Data_2.csv")
print(f"Reading: {csv_path}")

df = pd.read_csv(csv_path)

print(f"Loaded {len(df)} rows. Columns: {list(df.columns)}")
print(df.head(2))

# Normalise column names
df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

# Identify fraud and product-category columns
# Common column names in this dataset:
#   transaction_id, customer_id, product_category, purchase_amount,
#   account_age_days, transaction_hour, payment_method, is_fraudulent
fraud_col = next((c for c in df.columns if "fraud" in c), None)
category_col = next((c for c in df.columns if "category" in c or "product" in c), None)
amount_col = next((c for c in df.columns if "amount" in c or "price" in c), None)

print(f"\nKey columns → fraud: {fraud_col}, category: {category_col}, amount: {amount_col}")

# ---------- Overall stats ----------
total_transactions = len(df)
fraud_flag = df[fraud_col].astype(int) if fraud_col else None

total_fraud = int(fraud_flag.sum()) if fraud_flag is not None else None
overall_fraud_rate = round(total_fraud / total_transactions * 100, 2) if total_fraud is not None else None

avg_transaction_value = round(df[amount_col].mean(), 2) if amount_col else None
avg_fraud_transaction_value = round(
    df[fraud_flag == 1][amount_col].mean(), 2
) if (fraud_flag is not None and amount_col) else None

# ---------- Category breakdown ----------
category_stats = {}
if category_col and fraud_col:
    grouped = df.groupby(category_col)
    for cat, group in grouped:
        n = len(group)
        n_fraud = int(group[fraud_col].astype(int).sum())
        category_stats[str(cat)] = {
            "total_transactions": n,
            "fraud_transactions": n_fraud,
            "fraud_rate_pct": round(n_fraud / n * 100, 2) if n > 0 else 0,
            "avg_transaction_value": round(group[amount_col].mean(), 2) if amount_col else None,
        }

# Clothing / apparel row
clothing_keywords = ["cloth", "apparel", "fashion", "wear", "garment", "dress", "shirt"]
clothing_key = next(
    (k for k in category_stats if any(kw in k.lower() for kw in clothing_keywords)),
    None,
)
clothing_stats = category_stats.get(clothing_key, {})

# ---------- Payment method breakdown ----------
payment_col = next((c for c in df.columns if "payment" in c), None)
payment_fraud = {}
if payment_col and fraud_col:
    for method, group in df.groupby(payment_col):
        n = len(group)
        n_fraud = int(group[fraud_col].astype(int).sum())
        payment_fraud[str(method)] = {
            "total": n,
            "fraud": n_fraud,
            "fraud_rate_pct": round(n_fraud / n * 100, 2) if n > 0 else 0,
        }

# ---------- Time-of-day breakdown ----------
hour_col = next((c for c in df.columns if "hour" in c or "time" in c), None)
hourly_fraud = {}
if hour_col and fraud_col:
    for hour, group in df.groupby(hour_col):
        n = len(group)
        n_fraud = int(group[fraud_col].astype(int).sum())
        hourly_fraud[str(hour)] = {
            "total": n,
            "fraud": n_fraud,
            "fraud_rate_pct": round(n_fraud / n * 100, 2) if n > 0 else 0,
        }

# ---------- Assemble output ----------
stats = {
    "dataset_info": {
        "source": "shriyashjagtap/fraudulent-e-commerce-transactions",
        "total_rows": total_transactions,
        "columns": list(df.columns),
    },
    "overall": {
        "total_transactions": total_transactions,
        "total_fraud_transactions": total_fraud,
        "overall_fraud_rate_pct": overall_fraud_rate,
        "avg_transaction_value": avg_transaction_value,
        "avg_fraud_transaction_value": avg_fraud_transaction_value,
    },
    "by_category": category_stats,
    "clothing_category": {
        "matched_key": clothing_key,
        **clothing_stats,
    },
    "by_payment_method": payment_fraud,
    "by_hour": hourly_fraud,
}

output_path = "clarion_clothing_stats.json"
with open(output_path, "w") as f:
    json.dump(stats, f, indent=2)

print(f"\n✓ Saved: {output_path}")
print(f"  Total transactions : {total_transactions:,}")
print(f"  Total fraud        : {total_fraud:,}")
print(f"  Overall fraud rate : {overall_fraud_rate}%")
print(f"  Clothing category  : {clothing_key} → {clothing_stats.get('fraud_rate_pct')}% fraud rate")
