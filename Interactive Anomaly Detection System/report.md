# Interactive Anomaly Detection Using Isolation Forest — Report

## 1. What Is Anomaly Detection?

**Anomaly detection** (also called outlier detection) is the task of identifying observations that deviate substantially from the majority of data. Unlike supervised classification, real-world anomaly detection often operates in **unsupervised** settings where labeled examples of rare defects, intrusions, or unusual behaviors are scarce or unavailable during training.

---

## 2. How Isolation Forest Works

**Isolation Forest** (Liu, Ting, & Zhou, 2008) isolates observations rather than profiling normal density:
1. It builds an ensemble of random binary **isolation trees (`iTrees`)** by repeatedly picking a random feature and a random split value between that feature's minimum and maximum.
2. Because anomalies are few and lie far from dense normal clusters, they require **far fewer random splits (shorter average path lengths)** from the root to a leaf than normal observations.
3. Averaging path lengths across `n_estimators` trees produces a stable anomaly score for every record.

---

## 3. Why Isolation Forest Is Suitable for Unsupervised Anomaly Detection

- **No Labeled Anomalies Required:** Learns directly from unlabeled tabular data.
- **Linear Scalability:** Runs in sub-second time even on thousands of records without expensive pairwise distance matrices (unlike k-NN or LOF).
- **Handles Multivariate Interactions:** Detects points that look normal along single features individually but are unusual in combination.
- **Scale Invariance:** Tree splits do not require feature standardization, making it straightforward to run across mixed numeric units.

---

## 4. How `contamination` and `n_estimators` Affect Detection

- **Contamination (`0.01`–`0.50`, default `0.05`):** Sets the expected proportion of outliers in the dataset, shifting the threshold offset applied to the raw isolation score. Increasing `contamination` flags a larger percentage of points as anomalies (`-1`), while decreasing it restricts alerts to only the most extreme outliers.
- **Number of Estimators (`50`–`500`, default `100`):** Controls how many random trees form the ensemble. Larger ensembles reduce random variance and stabilize borderline anomaly assignments at the cost of roughly linear increases in execution time.

---

## 5. Interpretation of Anomaly Scores

Scikit-learn's `IsolationForest.decision_function(X)` yields positive scores for inliers and negative scores for outliers. To make the interface intuitive, our backend reports:

$$\text{Displayed Anomaly Score} = -\text{decision\_function}(X)$$

Under this convention:
- **Higher scores indicate stronger anomalies.**
- **`0.0` is the decision boundary:** Observations with `score > 0.0` are classified as **Anomaly (`-1`)**, and observations with `score <= 0.0` are classified as **Normal (`1`)**.

---

## 6. Actual Observations from Application Testing

All measurements below were observed directly by running the Flask backend (`random_state=42`) on the two included datasets:

### A. Synthetic Anomaly Dataset (`300` rows, `4` numerical features, `3` imputed missing values)

| Contamination | Estimators | Normal (`1`) | Anomalies (`-1`) | Anomaly % | Execution Time |
|---:|---:|---:|---:|---:|---:|
| `0.01` | `100` | 297 | 3 | 1.00% | ~199 ms |
| **`0.05`** | **`100`** | **285** | **15** | **5.00%** | **~137 ms** |
| `0.10` | `100` | 270 | 30 | 10.00% | ~137 ms |
| `0.20` | `100` | 240 | 60 | 20.00% | ~137 ms |

- At `contamination = 0.05`, Isolation Forest isolated all `15` (`5.00%`) injected multivariate outliers cleanly without false negatives, even after median imputation of the `3` missing numerical entries and automatic exclusion of non-numerical `record_id` and `region`.

### B. Real-World UCI Wine Quality Red Dataset (`1,599` rows, `11` physicochemical features)

| Contamination | Estimators | Normal (`1`) | Anomalies (`-1`) | Anomaly % | Execution Time | Score Range |
|---:|---:|---:|---:|---:|---:|---|
| `0.01` | `100` | 1,583 | 16 | 1.00% | ~167 ms | `[-0.2490, 0.0728]` |
| `0.05` | `100` | 1,519 | 80 | 5.00% | ~153 ms | `[-0.1751, 0.1467]` |
| `0.10` | `100` | 1,440 | 159 | 9.94% | ~170 ms | `[-0.1373, 0.1846]` |
| `0.05` | `50` | 1,520 | 79 | 4.94% | ~82 ms | — |
| `0.05` | `300` | 1,519 | 80 | 5.00% | ~503 ms | — |
| `0.05` | `500` | 1,519 | 80 | 5.00% | ~821 ms | — |

- Increasing `contamination` from `0.01` to `0.10` expanded flagged wine samples from `16` to `159` and shifted the upper anomaly score range from `0.0728` to `0.1846`.
- Increasing `n_estimators` from `50` to `500` stabilized the count at `80` anomalies (from `79` at `50` trees) while increasing runtime linearly from `~82 ms` to `~821 ms`.
- Note: Flagged samples in the Wine Quality dataset represent chemically atypical observations (e.g., unusual sulfur dioxide, chlorides, or residual sugar combinations), **not** confirmed defects or data errors.

---

## 7. Real-World Applications

- **Fraud Detection:** Highlighting unusual transaction amounts, velocity bursts, or atypical session behavior for analyst triage when labeled fraud examples lag behind new attack vectors.
- **Network Security:** Identifying abnormal packet rates, port-scan spikes, or irregular login latencies in server telemetry.
- **Manufacturing Quality Control:** Flagging defective batches or sensor drift across multivariate physical measurements (e.g., acidity, density, pressure, temperature).

---

## 8. Limitations and Conclusion

### Limitations
- **Sensitivity to `contamination`:** Because Isolation Forest is unsupervised, the `contamination` parameter forces a cutoff assumption; if the true outlier rate differs significantly, the model will either over-flag normal records or miss genuine outliers.
- **Axis-Aligned Splits & High Dimensionality:** Standard Isolation Forest splits one feature at a time, which can struggle with strongly correlated diagonal manifolds or very high-dimensional noisy feature spaces.
- **Statistical Outlier $\neq$ Verified Error:** An anomaly score measures statistical isolation, not ground-truth fraud, fault, or malfunction; domain review is always required.

### Conclusion
The interactive Isolation Forest application provides fast, reproducible, and transparent multivariate anomaly exploration across both synthetic and real-world datasets, enabling users to tune `contamination`, ensemble size, and feature subsets dynamically while keeping axis exploration client-side and validating inputs robustly.
