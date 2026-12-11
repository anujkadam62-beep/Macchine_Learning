"""Flask backend serving the Isolation Forest Anomaly Detection application."""

from __future__ import annotations

from collections import OrderedDict
import io
import os
from pathlib import Path
import threading
import uuid

from flask import Flask, jsonify, render_template, request
import pandas as pd

from anomaly_detector import (
    DatasetValidationError,
    ParameterValidationError,
    parse_and_validate_dataframe,
    run_isolation_forest,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

EXAMPLE_DATASETS = {
    "synthetic": {
        "filename": "synthetic_anomalies.csv",
        "title": "Synthetic Anomaly Dataset (300 records, 15 outliers + 3 missing values)",
        "source": "Generated with fixed seed (42): 285 normal clusters + 15 injected multivariate outliers.",
    },
    "real_world": {
        "filename": "real_world_dataset.csv",
        "title": "UCI Wine Quality — Red Wine Physicochemical Dataset (1,599 records)",
        "source": "UCI Machine Learning Repository / OpenML ID 40691 (Cortez et al., 2009).",
    },
}

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB limit
MAX_CACHED_DATASETS = 16

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

# Thread-safe bounded in-memory dataset store (never writes user CSVs permanently to disk)
_DATASET_CACHE: OrderedDict[str, dict] = OrderedDict()
_CACHE_LOCK = threading.Lock()


def _store_dataset(parsed: dict, name: str, source_description: str) -> str:
    """Store a parsed dataset in bounded memory and return its dataset_id token."""
    dataset_id = str(uuid.uuid4())
    entry = {
        "name": name,
        "source_description": source_description,
        **parsed,
    }
    with _CACHE_LOCK:
        _DATASET_CACHE[dataset_id] = entry
        _DATASET_CACHE.move_to_end(dataset_id)
        while len(_DATASET_CACHE) > MAX_CACHED_DATASETS:
            _DATASET_CACHE.popitem(last=False)
    return dataset_id


def _get_dataset(dataset_id: str) -> dict | None:
    """Retrieve a cached parsed dataset by token."""
    with _CACHE_LOCK:
        entry = _DATASET_CACHE.get(dataset_id)
        if entry is not None:
            _DATASET_CACHE.move_to_end(dataset_id)
        return entry


def _dataset_metadata_payload(dataset_id: str, entry: dict) -> dict:
    """Build JSON response payload describing a loaded dataset."""
    return {
        "dataset_id": dataset_id,
        "dataset_name": entry["name"],
        "source_description": entry["source_description"],
        "total_records": entry["total_records"],
        "total_columns": entry["total_columns"],
        "all_columns": entry["all_columns"],
        "numerical_columns": entry["numerical_columns"],
        "excluded_columns": entry["excluded_columns"],
        "total_missing_values": entry["total_missing_values"],
        "numerical_missing_values": entry["numerical_missing_values"],
        "missing_by_column": entry["missing_by_column"],
        "preview": entry["preview"],
    }


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({"error": "Uploaded file exceeds the 10 MB size limit."}), 413


@app.route("/", methods=["GET"])
def index():
    """Serve the interactive single-page anomaly detection web interface."""
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    """Lightweight health check endpoint for cloud deployment."""
    return jsonify({"status": "ok"})


@app.route("/api/example/<dataset_key>", methods=["GET"])
def load_example(dataset_key: str):
    """Load one of the built-in example datasets from task3/data/."""
    meta = EXAMPLE_DATASETS.get(dataset_key)
    if meta is None:
        return jsonify({"error": f"Unknown example dataset '{dataset_key}'."}), 404

    csv_path = DATA_DIR / meta["filename"]
    if not csv_path.exists():
        return jsonify({"error": f"Example dataset file '{meta['filename']}' was not found on server."}), 404

    try:
        df = pd.read_csv(csv_path)
        parsed = parse_and_validate_dataframe(df)
        dataset_id = _store_dataset(parsed, meta["title"], meta["source"])
        return jsonify(_dataset_metadata_payload(dataset_id, _get_dataset(dataset_id)))
    except DatasetValidationError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Failed to load example dataset: {exc}"}), 500


@app.route("/api/upload", methods=["POST"])
def upload_csv():
    """Accept, validate, and parse an uploaded CSV file in memory."""
    if "file" not in request.files:
        return jsonify({"error": "No file part found in the upload request."}), 400

    uploaded = request.files["file"]
    filename = (uploaded.filename or "").strip()
    if not filename:
        return jsonify({"error": "Please select a CSV file before uploading."}), 400

    if not filename.lower().endswith(".csv"):
        return jsonify({"error": "Unsupported file type. Please upload a valid .csv file."}), 400

    raw_bytes = uploaded.read()
    if not raw_bytes or not raw_bytes.strip():
        return jsonify({"error": "The uploaded CSV file is empty."}), 400

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except UnicodeDecodeError:
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding="latin-1")
        except Exception:
            return jsonify({"error": "Unable to decode the CSV file. Ensure it is UTF-8 or Latin-1 encoded."}), 400
    except pd.errors.EmptyDataError:
        return jsonify({"error": "The uploaded CSV file contains no rows or columns."}), 400
    except pd.errors.ParserError as exc:
        return jsonify({"error": f"Invalid CSV format: {exc}"}), 400
    except Exception as exc:
        return jsonify({"error": f"Could not read CSV file: {exc}"}), 400

    try:
        parsed = parse_and_validate_dataframe(df)
    except DatasetValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    dataset_id = _store_dataset(parsed, filename, "User-uploaded CSV file (processed in memory)")
    return jsonify(_dataset_metadata_payload(dataset_id, _get_dataset(dataset_id)))


@app.route("/api/detect", methods=["POST"])
def detect_anomalies():
    """Run Isolation Forest on a cached dataset using user-selected features and parameters."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON request body."}), 400

    dataset_id = payload.get("dataset_id")
    if not dataset_id or not isinstance(dataset_id, str):
        return jsonify({"error": "Missing dataset identifier. Please load or upload a dataset first."}), 400

    entry = _get_dataset(dataset_id)
    if entry is None:
        return jsonify({"error": "Dataset session expired or not found. Please reload or re-upload the dataset."}), 404

    selected_features = payload.get("features")
    contamination = payload.get("contamination", 0.05)
    n_estimators = payload.get("n_estimators", 100)

    try:
        results = run_isolation_forest(
            parsed_dataset=entry,
            selected_features=selected_features,
            contamination=contamination,
            n_estimators=n_estimators,
        )
        return jsonify(results)
    except (ParameterValidationError, DatasetValidationError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Anomaly detection failed: {exc}"}), 500


if __name__ == "__main__":
    # Bind to 0.0.0.0 for GitHub Codespaces port forwarding and local access (http://127.0.0.1:5000)
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
