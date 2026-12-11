# Calibrated Probability Scoring Model (`task1`)

## Overview

This project builds a beginner-friendly, leakage-free machine learning workflow that produces **calibrated probability scores** rather than hard binary classification labels. Using the **Breast Cancer Wisconsin** dataset, it trains **Logistic Regression** (with a `StandardScaler` pipeline) and **Random Forest** classifiers, applies **Platt Scaling (Sigmoid Calibration)** and **Isotonic Regression** on a dedicated calibration split, and evaluates all six model variants on an untouched test set.

---

## Dataset Information

- **Source:** Scikit-learn (`sklearn.datasets.load_breast_cancer`)
- **Size:** 569 samples, 30 numeric features, 0 missing values
- **Target Definition:** Remapped so **Malignant = `1` (positive class, 212 samples / 37.26%)** and **Benign = `0` (negative class, 357 samples / 62.74%)**
- **Stratified Split (`random_state=42`):**
  - Training set: 60% (341 samples) — model fitting & feature scaling
  - Calibration set: 20% (114 samples) — post-hoc probability calibration
  - Testing set: 20% (114 samples) — final evaluation only

---

## Folder Structure

```text
task1/
├── calibrated_probability_model.ipynb   # Executed Jupyter Notebook with code, metrics, plots, and findings
├── requirements.txt                     # Python dependencies
├── README.md                            # Project overview and execution instructions
└── report.md                            # Findings, metric comparison, and conclusion
```

---

## Installation

1. Ensure Python 3.10+ is installed (tested with Python 3.14 and `scikit-learn>=1.6.0`).
2. Install dependencies from inside the `task1` directory:

```bash
cd task1
pip install -r requirements.txt
```

---

## Execution Instructions

### Option 1: Interactive Jupyter Notebook / JupyterLab

```bash
cd task1
jupyter notebook calibrated_probability_model.ipynb
```

Then run **Kernel -> Restart & Run All** to execute every cell from top to bottom.

### Option 2: Headless Re-Execution via CLI

```bash
cd task1
jupyter nbconvert --to notebook --execute --inplace calibrated_probability_model.ipynb
```

---

## Key Deliverables & Metrics Evaluated

All six variants (`Uncalibrated`, `Platt Scaling`, and `Isotonic Regression` for both Logistic Regression and Random Forest) are compared on the untouched test set using:
- **Expected Calibration Error (ECE)** with 10 equal-width probability bins
- **Brier Score**
- **Log Loss**
- **ROC-AUC Score**

Visualizations included directly in the notebook:
- Reliability diagrams with the perfect calibration reference line ($y = x$)
- Uncalibrated vs. calibrated probability comparison plots
- Predicted probability distribution histograms across all six variants
- ECE comparison bar chart

See [report.md](./report.md) for the complete evaluation table, analysis of actual results, and conclusions.
