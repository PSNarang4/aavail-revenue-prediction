"""
generate_data.py

Creates synthetic AAVAIL-style transaction JSON files so the whole
pipeline runs end-to-end out of the box.

If you have the real AAVAIL cs-train / cs-production JSON files,
just drop them into data/cs-train and data/cs-production and skip
running this script.
"""

import os
import json
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

COUNTRIES = [
    "united_kingdom", "eire", "germany", "france", "norway",
    "spain", "singapore", "portugal", "hong_kong", "netherlands"
]

STREAM_IDS = [f"stream_{i}" for i in range(1, 51)]


def make_month_file(year, month, n_days, out_dir):
    records = []
    start = datetime(year, month, 1)
    for d in range(n_days):
        day = start + timedelta(days=d)
        n_transactions = np.random.randint(20, 80)
        for _ in range(n_transactions):
            country = np.random.choice(COUNTRIES, p=[
                0.55, 0.08, 0.07, 0.06, 0.04, 0.04, 0.04, 0.04, 0.04, 0.04
            ])
            price = float(np.round(np.random.gamma(2.0, 2.5), 2))
            times_viewed = int(np.random.poisson(3) + 1)
            record = {
                "country": country,
                "customer_id": float(np.random.randint(10000, 99999)),
                "invoice": str(np.random.randint(100000, 999999)),
                "price": price,
                "stream_id": np.random.choice(STREAM_IDS),
                "times_viewed": times_viewed,
                "year": day.year,
                "month": day.month,
                "day": day.day,
            }
            records.append(record)
    fname = os.path.join(out_dir, f"invoices-{year}-{month:02d}.json")
    with open(fname, "w") as f:
        json.dump(records, f)
    return fname


def build_dataset(out_dir, year_start=2017, month_start=11,
                   n_months=16):
    os.makedirs(out_dir, exist_ok=True)
    y, m = year_start, month_start
    files = []
    for _ in range(n_months):
        n_days = 28  # keep it simple/consistent across months
        files.append(make_month_file(y, m, n_days, out_dir))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return files


if __name__ == "__main__":
    train_dir = os.path.join(os.path.dirname(__file__), "data", "cs-train")
    prod_dir = os.path.join(os.path.dirname(__file__), "data", "cs-production")

    train_files = build_dataset(train_dir, year_start=2017, month_start=11, n_months=16)
    prod_files = build_dataset(prod_dir, year_start=2019, month_start=3, n_months=4)

    print(f"Wrote {len(train_files)} training files to {train_dir}")
    print(f"Wrote {len(prod_files)} production files to {prod_dir}")
