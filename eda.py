"""
eda.py

Exploratory data analysis for the AAVAIL revenue data. Produces a
handful of saved plots (not just printouts) under eda_plots/:

  01_daily_revenue_all_countries.png
  02_monthly_seasonality.png
  03_revenue_by_country_top10.png
  04_model_vs_baseline_rmse.png

Run with:  python3 eda.py
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import cslib
import model as model_lib

HERE = os.path.dirname(__file__)
DATA_DIR = os.path.join(HERE, "data", "cs-train")
PLOT_DIR = os.path.join(HERE, "eda_plots")
os.makedirs(PLOT_DIR, exist_ok=True)


def plot_daily_revenue(df):
    ts = cslib.convert_to_ts(df)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(ts.index, ts["revenue"])
    ax.set_title("Daily Revenue - All Countries Combined")
    ax.set_xlabel("Date")
    ax.set_ylabel("Revenue")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "01_daily_revenue_all_countries.png"))
    plt.close(fig)


def plot_monthly_seasonality(df):
    ts = cslib.convert_to_ts(df)
    monthly = ts.groupby("month")["revenue"].mean()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(monthly.index, monthly.values)
    ax.set_title("Average Daily Revenue by Month (Seasonality)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Avg Daily Revenue")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "02_monthly_seasonality.png"))
    plt.close(fig)


def plot_revenue_by_country(df):
    totals = df.groupby("country")["price"].sum().sort_values(ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(totals.index[::-1], totals.values[::-1])
    ax.set_title("Total Revenue by Country (Top 10)")
    ax.set_xlabel("Total Revenue")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "03_revenue_by_country_top10.png"))
    plt.close(fig)


def plot_model_vs_baseline():
    """Requires train_all() to have been run already, or runs it now."""
    results = model_lib.train_all(DATA_DIR, tag="eda", top_n_countries=6)
    labels = [r["country"] for r in results]
    model_rmse = [r["rmse"] for r in results]
    baseline_rmse = [r["baseline_rmse"] for r in results]

    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(9, 4))
    width = 0.35
    ax.bar([i - width / 2 for i in x], baseline_rmse, width, label="Baseline (mean)")
    ax.bar([i + width / 2 for i in x], model_rmse, width, label="Selected model")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("RMSE (lower is better)")
    ax.set_title("Trained Model vs. Baseline")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "04_model_vs_baseline_rmse.png"))
    plt.close(fig)

    # clean up the "eda" tagged model artifacts this created
    import glob
    for f in glob.glob(os.path.join(model_lib.MODEL_DIR, "*-eda.joblib")):
        os.remove(f)


if __name__ == "__main__":
    df = cslib.fetch_data(DATA_DIR)
    print(f"Loaded {len(df)} rows, {df['country'].nunique()} countries")

    plot_daily_revenue(df)
    plot_monthly_seasonality(df)
    plot_revenue_by_country(df)
    plot_model_vs_baseline()

    print(f"Saved plots to {PLOT_DIR}")
