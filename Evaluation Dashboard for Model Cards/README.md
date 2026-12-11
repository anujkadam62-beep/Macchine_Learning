# Credit Card Fraud Detection — Model Evaluation & Model Card Dashboard (`task2`)

## Project Overview

This project evaluates and compares two binary classification models—**Logistic Regression** and **Random Forest**—on a real-world, severely imbalanced **Credit Card Fraud Detection** dataset, and presents their performance, threshold trade-offs, and **Model Cards** inside an interactive **Streamlit + Plotly** dashboard.

---

## Dataset Source & Placement

- **Dataset:** Credit Card Fraud Detection (European cardholder transactions, September 2013, ULB Machine Learning Group).
- **Official Sources:**
  - OpenML Dataset ID `1597`: <https://www.openml.org/d/1597>
  - Kaggle: <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>
- **Dataset Summary:** `284,807` real anonymized transactions (`284,315` legitimate, `492` fraudulent — `0.1727%` fraud rate, `577.9 : 1` imbalance ratio), `29` numeric predictors (`V1`–`V28` PCA components and `Amount`), and binary `Class` target (`1 = Fraudulent`, `0 = Legitimate`), with `0` missing values.
- **Placement:** The dataset is stored at `task2/data/creditcard.csv`. If downloading manually from Kaggle or OpenML, place the CSV file at `task2/data/creditcard.csv` before running the notebook.

---

## Folder Structure

```text
task2/
├── model_evaluation.ipynb   # Executed notebook: EDA, preprocessing, training, evaluation, plots
├── app.py                   # Interactive Streamlit + Plotly evaluation & model card dashboard
├── requirements.txt         # Python dependencies
├── README.md                # Setup, dataset info, and execution instructions
├── report.md                # Evaluation findings, business impact analysis, and conclusions
├── data/
│   └── creditcard.csv       # Original European cardholder transactions dataset
├── models/
│   ├── logistic_regression.joblib   # Trained StandardScaler + LogisticRegression pipeline
│   └── random_forest.joblib         # Trained RandomForestClassifier
└── results/
    ├── metrics.csv          # Baseline evaluation metrics (threshold = 0.50)
    └── predictions.csv      # Untouched test labels, predicted labels, and fraud probabilities
```

---

## Installation & Execution Instructions

### 1. Install Dependencies

```bash
cd task2
pip install -r requirements.txt
```

### 2. Run Analysis, Training, and Evaluation Notebook

```bash
jupyter notebook model_evaluation.ipynb
```

Execute all cells from top to bottom (or run `jupyter nbconvert --to notebook --execute --inplace model_evaluation.ipynb`). This saves the trained models into `models/` and evaluation outputs into `results/`.

### 3. Launch the Interactive Dashboard

After executing the notebook (so `models/` and `results/` are populated), launch Streamlit:

```bash
streamlit run app.py
```

The dashboard loads the persisted artifacts directly without retraining models on startup.

---

## Dashboard Features

- **Dataset Overview & Class Distribution:** Total, legitimate, and fraudulent counts, imbalance ratio, and log-scale class bar chart.
- **Model Selector & Threshold Slider:** Inspect **Logistic Regression** or **Random Forest** and dynamically adjust the classification threshold (`0.01`–`0.99`).
- **Dynamic Metrics & Confusion Matrix:** Live updates to Precision, Recall, F1-Score, Accuracy, and the TP/FP/FN/TP confusion matrix heatmap.
- **ROC & Precision-Recall Curves:** Side-by-side curve comparison against random and prevalence baselines.
- **Comparison Table, Bar Chart & Model Cards:** Full metric breakdown and structured model cards detailing intended use, strengths, limitations, and risks.
