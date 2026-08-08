"""
app.py

Flask API for the AAVAIL revenue prediction model. Calls into
cslib.py (data), model.py (train/load), and logger.py (monitoring) -
each of which stays as its own module so this file only handles
routing and input validation.

Endpoints
---------
GET  /                          health check
POST /train                     retrain all models   {"tag": "prod"}
POST /predict                   {"country": "germany", "date": "2019-05-01"}
                                 country="all" (or omitted) -> combined model
GET  /logs/<kind>?tag=prod      kind = "train" or "predict"
"""

import os
import time
from datetime import datetime

from flask import Flask, request, jsonify

import cslib
import model as model_lib
from logger import update_predict_log, Timer, _log_path

app = Flask(__name__)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "cs-train")


@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "aavail-revenue-api"})


@app.route("/train", methods=["POST"])
def train():
    payload = request.get_json(silent=True) or {}
    tag = payload.get("tag", "prod")
    try:
        results = model_lib.train_all(DATA_DIR, tag=tag)
        return jsonify({"status": "success", "results": results}), 200
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


def _validate_predict_payload(payload):
    """Minimum required input for a prediction, per the business
    requirements: a target date and a country (country may be the
    literal 'all' for the combined model)."""
    if payload is None:
        return "Request body must be JSON"
    if "date" not in payload:
        return "Missing required field: 'date' (YYYY-MM-DD)"
    try:
        datetime.strptime(payload["date"], "%Y-%m-%d")
    except (ValueError, TypeError):
        return "Field 'date' must be a string in YYYY-MM-DD format"
    country = payload.get("country", "all")
    if not isinstance(country, str) or not country:
        return "Field 'country' must be a non-empty string, or omitted for 'all'"
    return None


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True)
    error = _validate_predict_payload(payload)
    if error:
        return jsonify({"status": "error", "message": error}), 400

    country_raw = payload.get("country", "all")
    country = None if country_raw.lower() == "all" else country_raw.lower()
    target_date = payload["date"]
    tag = payload.get("tag", "prod")

    with Timer() as t:
        try:
            bundle = model_lib.load_model(country, tag=tag)
        except FileNotFoundError as e:
            return jsonify({"status": "error", "message": str(e)}), 404

        try:
            df = cslib.fetch_data(DATA_DIR)
            ts = cslib.convert_to_ts(df, country=country)
            X, y, dates = cslib.engineer_features(ts)
        except ValueError as e:
            return jsonify({"status": "error", "message": str(e)}), 404

        if len(X) == 0:
            return jsonify(
                {"status": "error", "message": "No feature rows available to predict from"}
            ), 404

        latest_features = X.iloc[[-1]]
        y_pred = float(bundle["model"].predict(latest_features)[0])

    label = country if country else "all"
    update_predict_log(
        country=label,
        y_pred=round(y_pred, 2),
        target_date=target_date,
        model_version=bundle["version"],
        runtime=t.elapsed,
        tag=tag,
    )

    return jsonify({
        "status": "success",
        "country": label,
        "target_date": target_date,
        "predicted_revenue": round(y_pred, 2),
        "model_used": bundle["model_name"],
        "model_version": bundle["version"],
    }), 200


@app.route("/logs/<kind>", methods=["GET"])
def get_logs(kind):
    if kind not in ("train", "predict"):
        return jsonify({"status": "error", "message": "kind must be 'train' or 'predict'"}), 400
    tag = request.args.get("tag", "prod")
    path = _log_path(kind, tag=tag)
    if not os.path.isfile(path):
        return jsonify({"status": "success", "log": []}), 200
    with open(path, "r") as f:
        lines = f.read().splitlines()
    return jsonify({"status": "success", "log": lines}), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=False)
