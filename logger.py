"""
logger.py

Lightweight CSV-based logging for the AAVAIL model.

Two log types are kept separate:
  - training logs (logs/train-<tag>.log)
  - prediction logs (logs/predict-<tag>.log)

`tag` defaults to "prod" but unit tests pass tag="test" so read/write
unit tests never touch (and can't corrupt) production log files.

Logged fields deliberately keep to what is essential for monitoring
performance over time: timestamp, model_version, inputs summary,
outputs, and runtime - raw request bodies are NOT logged verbatim.
"""

import os
import csv
import time
from datetime import datetime

LOG_DIR = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(LOG_DIR, exist_ok=True)


def _log_path(kind, tag="prod"):
    return os.path.join(LOG_DIR, f"{kind}-{tag}.log")


def _write_row(path, header, row):
    file_exists = os.path.isfile(path)
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(header)
        writer.writerow(row)


def update_train_log(country, data_shape, eval_metric, model_version,
                      runtime, tag="prod"):
    header = [
        "timestamp", "country", "data_shape", "eval_metric",
        "model_version", "runtime",
    ]
    row = [
        datetime.now().isoformat(), country, data_shape,
        eval_metric, model_version, runtime,
    ]
    _write_row(_log_path("train", tag), header, row)


def update_predict_log(country, y_pred, target_date, model_version,
                        runtime, tag="prod"):
    header = [
        "timestamp", "country", "prediction", "target_date",
        "model_version", "runtime",
    ]
    row = [
        datetime.now().isoformat(), country, y_pred, target_date,
        model_version, runtime,
    ]
    _write_row(_log_path("predict", tag), header, row)


class Timer:
    """Small context manager to measure runtime for logging calls."""

    def __enter__(self):
        self._start = time.time()
        return self

    def __exit__(self, *exc):
        self.elapsed = round(time.time() - self._start, 4)
