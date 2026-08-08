"""
model.py

Trains and compares candidate models for AAVAIL revenue forecasting,
then persists the best model per country (plus an "all") to
models/.

Models compared:
  - Baseline: DummyRegressor (predicts the mean - the naive baseline
    every real model must beat)
  - Linear Regression
  - Random Forest Regressor

Selection metric: RMSE on a held-out time-based test split (the
last 20% of dates), since shuffling time series data would leak
future information into training.
"""

import os
import time
import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_squared_error

import cslib
from logger import update_train_log

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
MODEL_VERSION = "0.1"
os.makedirs(MODEL_DIR, exist_ok=True)


def _time_based_split(X, y, test_frac=0.2):
    n_test = max(1, int(len(X) * test_frac))
    X_train, X_test = X.iloc[:-n_test], X.iloc[-n_test:]
    y_train, y_test = y.iloc[:-n_test], y.iloc[-n_test:]
    return X_train, X_test, y_train, y_test


def _candidate_models():
    return {
        "baseline_mean": DummyRegressor(strategy="mean"),
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=100, max_depth=8, random_state=42
        ),
    }


def train_model_for_country(df, country, tag="prod", verbose=True):
    """
    Train and compare candidate models for a single country (or
    country=None for all countries combined), save the winner, and
    write a training log entry.
    """
    start = time.time()

    ts = cslib.convert_to_ts(df, country=country)
    X, y, dates = cslib.engineer_features(ts)

    if len(X) < 10:
        raise ValueError(
            f"Not enough data to train a model for country={country} "
            f"({len(X)} usable rows)"
        )

    X_train, X_test, y_train, y_test = _time_based_split(X, y)

    results = {}
    for name, model in _candidate_models().items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        results[name] = {"model": model, "rmse": rmse}
        if verbose:
            print(f"  [{country or 'all'}] {name}: RMSE={rmse:.2f}")

    best_name = min(results, key=lambda k: results[k]["rmse"])
    best_model = results[best_name]["model"]
    best_rmse = results[best_name]["rmse"]

    label = country if country else "all"
    model_path = os.path.join(MODEL_DIR, f"model-{label}-{tag}.joblib")
    joblib.dump(
        {"model": best_model, "model_name": best_name,
         "version": MODEL_VERSION, "features": list(X.columns)},
        model_path,
    )

    runtime = round(time.time() - start, 4)
    update_train_log(
        country=label,
        data_shape=str(X.shape),
        eval_metric=f"rmse={best_rmse:.2f} ({best_name} beat baseline={results['baseline_mean']['rmse']:.2f})",
        model_version=MODEL_VERSION,
        runtime=runtime,
        tag=tag,
    )

    return {
        "country": label,
        "best_model": best_name,
        "rmse": best_rmse,
        "baseline_rmse": results["baseline_mean"]["rmse"],
        "model_path": model_path,
    }


def train_all(data_dir, tag="prod", top_n_countries=None):
    """
    Train a per-country model plus one "all countries combined"
    model. Returns a summary list of results.
    """
    df = cslib.fetch_data(data_dir)
    countries = cslib.get_countries(data_dir)
    if top_n_countries:
        # keep it fast for demo/test purposes if requested
        counts = df["country"].value_counts()
        countries = counts.index[:top_n_countries].tolist()

    summary = []
    summary.append(train_model_for_country(df, country=None, tag=tag))
    for c in countries:
        try:
            summary.append(train_model_for_country(df, country=c, tag=tag))
        except ValueError as e:
            print(f"  skipping {c}: {e}")
    return summary


def load_model(country, tag="prod"):
    label = country if country else "all"
    model_path = os.path.join(MODEL_DIR, f"model-{label}-{tag}.joblib")
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"No trained model found for country='{label}' (tag={tag}). "
            f"Run train_all() first."
        )
    return joblib.load(model_path)


if __name__ == "__main__":
    here = os.path.dirname(__file__)
    train_dir = os.path.join(here, "data", "cs-train")
    results = train_all(train_dir, tag="prod")
    print("\nTraining summary:")
    for r in results:
        print(r)
