# Interactive Anomaly Detection System Using Isolation Forest (`task3`)

## Project Overview

A clean, beginner-friendly web application for **unsupervised anomaly detection** powered by **Scikit-learn's Isolation Forest**, a **Flask** REST backend, and an interactive **HTML5 / CSS3 / JavaScript / Plotly.js** frontend. Users can upload custom CSV datasets or load built-in examples, tune hyperparameters with live debounced updates, explore interactive scatter/histogram/donut visualizations, filter flagged anomalies, and export results as CSV.

---

## Folder Structure

```text
task3/
├── app.py                     # Flask application & JSON API endpoints
├── anomaly_detector.py        # CSV validation, preprocessing, and Isolation Forest logic
├── requirements.txt           # Python dependencies
├── README.md                  # Documentation, dataset sources, and deployment guide
├── report.md                  # Technical explanation, testing observations, and findings
├── render.yaml                # Render cloud deployment specification
├── .gitignore                 # Ignore cache, virtual environments, and temp files
├── templates/
│   └── index.html             # Responsive single-page application UI
├── static/
│   ├── css/
│   │   └── style.css          # Application styling
│   └── js/
│       └── script.js          # Fetch API calls, debouncing, Plotly.js charts, CSV export
└── data/
    ├── synthetic_anomalies.csv
    └── real_world_dataset.csv
```

---

## Example Datasets Included

1. **`data/synthetic_anomalies.csv`:**  
   - **Description:** `300` synthetic records (`285` normal observations + `15` injected multivariate outliers) across `4` numerical features (`transaction_amount`, `session_duration_sec`, `api_requests`, `latency_ms`), plus `record_id`, `region` (non-numerical), and `3` intentional missing numerical values (`NaN`) to demonstrate preprocessing.
2. **`data/real_world_dataset.csv`:**  
   - **Source:** UCI Machine Learning Repository — **Wine Quality (Red)** dataset via OpenML (`data_id=40691`; Cortez et al., 2009, <https://www.openml.org/d/40691>).  
   - **Description:** `1,599` real red wine samples with `11` continuous physicochemical measurements (`fixed_acidity`, `volatile_acidity`, `citric_acid`, `residual_sugar`, `chlorides`, `free_sulfur_dioxide`, `total_sulfur_dioxide`, `density`, `pH`, `sulphates`, `alcohol`) and `sample_id` (`WINE-0001`–`WINE-1599`).

---

## Local Execution

1. Navigate to the `task3` directory and install dependencies:

```bash
cd task3
pip install -r requirements.txt
```

2. Run the Flask server:

```bash
python app.py
```

3. Open in your browser (also compatible with GitHub Codespaces port forwarding on port `5000`):

```text
http://127.0.0.1:5000
```

---

## Key Features & Anomaly Score Convention

- **CSV Upload & Validation:** Supports `.csv` uploads up to `10 MB` (`5` to `50,000` rows, max `100` columns), automatically excludes non-numerical columns from model training, preserves row IDs, and imputes missing numerical values with column medians.
- **Interactive Parameters:** Configure `contamination` (`0.01`–`0.50`, default `0.05`) and `n_estimators` (`50`–`500`, default `100`) with `random_state=42`. Parameter changes trigger debounced Fetch API updates without refreshing the page.
- **No Unnecessary Retraining:** Changing scatter X/Y axes updates Plotly.js directly in the browser using cached scores and features.
- **Anomaly Score Convention:** Displayed score = `-decision_function(X)`. **Higher displayed scores indicate more anomalous observations**, with `0.0` as the exact decision boundary (`score > 0` $\rightarrow$ Anomaly `-1`; `score <= 0` $\rightarrow$ Normal `1`).

---

## Cloud Deployment (Render)

This project includes `render.yaml` configured with `rootDir: task3` and requires no paid services, API keys, or external databases.

### Manual Setup on Render
1. Push the repository to GitHub.
2. In Render, click **New + -> Web Service** and connect the repository.
3. Set **Root Directory** to `task3`.
4. Set **Build Command** to:
   ```bash
   pip install -r requirements.txt
   ```
5. Set **Start Command** to:
   ```bash
   gunicorn app:app --bind 0.0.0.0:$PORT
   ```
6. Deploy and verify `/api/health` returns `{"status": "ok"}`.
