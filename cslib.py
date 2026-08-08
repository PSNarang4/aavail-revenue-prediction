"""
cslib.py

Data ingestion + feature engineering utilities for the AAVAIL revenue
prediction capstone. Everything here is exposed as importable
functions (not just a notebook) so it can be called by app.py,
model.py, and unit tests, and reused/automated as a scheduled job.
"""

import os
import glob
import json
import pandas as pd
import numpy as np


def fetch_data(data_dir):
    """
    Ingest all AAVAIL JSON invoice files found under `data_dir`
    and combine them into a single pandas DataFrame.

    Parameters
    ----------
    data_dir : str
        Directory containing invoices-YYYY-MM.json files

    Returns
    -------
    pd.DataFrame
        Raw, row-level transaction data
    """
    json_files = sorted(glob.glob(os.path.join(data_dir, "*.json")))
    if not json_files:
        raise FileNotFoundError(f"No JSON files found in {data_dir}")

    all_records = []
    for fname in json_files:
        with open(fname, "r") as f:
            records = json.load(f)
        all_records.extend(records)

    df = pd.DataFrame(all_records)

    # normalize column names/types in case of minor schema drift
    df.columns = [c.lower().strip() for c in df.columns]
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["times_viewed"] = pd.to_numeric(df["times_viewed"], errors="coerce")
    df["date"] = pd.to_datetime(
        dict(year=df["year"], month=df["month"], day=df["day"])
    )
    df = df.dropna(subset=["price"])
    return df


def convert_to_ts(df, country=None):
    """
    Pivot/aggregate row-level transaction data into a daily
    time-series, optionally filtered to a single country.

    stream_id and customer_id are intentionally NOT carried forward
    as summarized features - they are unique identifiers that don't
    aggregate into a meaningful single daily value.

    Parameters
    ----------
    df : pd.DataFrame
        Output of fetch_data()
    country : str or None
        If provided, filter to a single country. If None, use all
        countries combined.

    Returns
    -------
    pd.DataFrame indexed by date with engineered daily features:
        revenue, purchases, unique_streams, total_views,
        year, month, day
    """
    data = df.copy()
    if country is not None:
        data = data[data["country"] == country]
        if data.empty:
            raise ValueError(f"No data found for country='{country}'")

    daily = (
        data.groupby("date")
        .agg(
            revenue=("price", "sum"),
            purchases=("price", "count"),
            unique_streams=("stream_id", "nunique"),
            total_views=("times_viewed", "sum"),
        )
        .sort_index()
    )

    # fill any missing calendar days so the series has no gaps
    full_range = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_range).fillna(0.0)
    daily.index.name = "date"

    daily["year"] = daily.index.year
    daily["month"] = daily.index.month
    daily["day"] = daily.index.day
    return daily


def engineer_features(ts_df, target_lag_days=30):
    """
    Build supervised-learning features from a daily time series:
    trailing 7/14/30-day rolling revenue, purchase and view sums,
    plus the target - revenue `target_lag_days` ahead.

    Returns X (features) and y (target), row-aligned and with any
    rows containing NaN (from rolling windows at the start of the
    series) dropped.
    """
    df = ts_df.copy()

    for window in (7, 14, 30, 70):
        df[f"revenue_rolling_{window}"] = df["revenue"].rolling(window).sum()
        df[f"purchases_rolling_{window}"] = df["purchases"].rolling(window).sum()
        df[f"views_rolling_{window}"] = df["total_views"].rolling(window).sum()

    df["target"] = df["revenue"].shift(-target_lag_days).rolling(30).sum()

    feature_cols = [c for c in df.columns if "rolling" in c]
    df_model = df.dropna(subset=feature_cols + ["target"])

    X = df_model[feature_cols]
    y = df_model["target"]
    dates = df_model.index
    return X, y, dates


def get_countries(data_dir):
    """Convenience helper: list distinct countries present in the data."""
    df = fetch_data(data_dir)
    return sorted(df["country"].unique().tolist())


if __name__ == "__main__":
    here = os.path.dirname(__file__)
    train_dir = os.path.join(here, "data", "cs-train")
    df = fetch_data(train_dir)
    print(f"Ingested {len(df)} rows from {train_dir}")
    print("Countries:", df["country"].unique())
    ts_all = convert_to_ts(df)
    print(ts_all.head())
