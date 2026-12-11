# Credit Card Fraud Detection — Model Evaluation & Findings Report

## 1. Why the Dataset Is Imbalanced

The **European Cardholder Credit Card Fraud Detection** dataset contains `284,807` real transactions recorded over two days, of which only `492` (`0.1727%`) are fraudulent (`Class = 1`) and `284,315` (`99.8273%`) are legitimate (`Class = 0`). This yields a legitimate-to-fraud class imbalance ratio of **`577.9 : 1`**. In real payment networks, fraudulent activity is inherently rare compared to everyday legitimate purchases, making severe class imbalance a defining challenge of fraud modeling.

---

## 2. Why Accuracy Alone Is Insufficient for Fraud Detection

On a dataset where `99.83%` of transactions are legitimate, a trivial model that predicts `"Legitimate (0)"` for every transaction achieves **`99.83%` accuracy** while catching **`0%` of fraud**. Even among trained classifiers, accuracy hides serious operational differences: at the default `0.50` threshold, **Logistic Regression** achieves `97.45%` accuracy while producing `1,447` false positives for only `90` true fraud catches (`Precision = 5.86%`). Therefore, fraud detection requires class-sensitive metrics: **Precision**, **Recall**, **F1-Score**, **ROC-AUC**, and especially **Average Precision (PR-AUC)**.

---

## 3. How Class Imbalance Was Handled

To prevent **data leakage** and address the `577.9 : 1` imbalance cleanly:
1. **Stratified Train-Test Split (`80% / 20%`, `random_state=42`):** Preserved the exact `0.1727%` fraud rate across the training set (`227,845` rows, `394` frauds) and untouched test set (`56,962` rows, `98` frauds).
2. **Leakage-Free Preprocessing Pipeline:** `StandardScaler` was placed inside a Scikit-learn `Pipeline` for Logistic Regression so scaling parameters were estimated solely from `X_train`.
3. **Cost-Sensitive Weighting (`class_weight="balanced"`):** Both **Logistic Regression** and **Random Forest** weighted minority fraud errors inversely proportional to class frequency during training rather than synthesizing fake fraud records.

---

## 4. Model Comparison Based on Actual Evaluation Results

Evaluated on the untouched testing set (`56,962` transactions, `98` frauds) at the default `0.50` threshold:

| Model | Precision | Recall | F1-Score | ROC-AUC | Accuracy | Average Precision (PR-AUC) | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | 0.0586 | **0.9184** | 0.1101 | **0.9714** | 0.9745 | 0.7182 | 90 | 1,447 | 8 | 55,417 |
| **Random Forest** | **0.9195** | 0.8163 | **0.8649** | 0.9673 | **0.9996** | **0.8664** | 80 | 7 | 18 | 56,857 |

### Key Observations
- **Ranking vs. Threshold Performance:** Logistic Regression achieved a slightly higher **ROC-AUC** (`0.9714` vs. `0.9673`) and caught `10` more frauds (`90` vs. `80`, **Recall** `0.9184` vs. `0.8163`). However, its balanced class weights pushed predicted probabilities upward globally, causing `1,447` false alarms (`Precision = 0.0586`, `F1-Score = 0.1101`).
- **PR-AUC Advantage of Random Forest:** **Random Forest** achieved **`0.8664` Average Precision** (vs. `0.7182` for Logistic Regression), **`0.9195` Precision** (only `7` false positives out of `56,864` legitimate test transactions), and **`0.8649` F1-Score**—demonstrating superior separation in the high-confidence region where fraud alerts actually operate.

---

## 5. Precision vs. Recall Trade-Off and Business Impact

- **False Positives (Legitimate Transactions Flagged as Fraud):**
  - *Business impact:* Declined purchases at checkout, customer embarrassment/friction, call-center and manual-review costs, and long-term customer churn (cardholders often switch cards after repeated false declines).
  - At `t = 0.50`, Logistic Regression triggers `1,447` false alerts (`~16` false alerts per true fraud caught), whereas Random Forest triggers only `7`.
- **False Negatives (Fraudulent Transactions Missed):**
  - *Business impact:* Direct financial loss from unauthorized charges, chargeback fees, and reputational harm.
  - At `t = 0.50`, Random Forest misses `18` of `98` frauds (`FN = 18`), whereas Logistic Regression misses only `8` (`FN = 8`).

---

## 6. Which Model Is Preferable for Fraud Detection and Why?

**Random Forest (`class_weight="balanced"`)** is preferable for operational fraud detection because:
1. It delivers a dramatically higher **F1-Score (`0.8649` vs. `0.1101`)** and **Average Precision (`0.8664` vs. `0.7182`)**, maintaining `91.95%` precision with only `7` false positives on `56,962` test transactions.
2. In production banking systems, flagging `1,447` legitimate customers (as uncalibrated balanced Logistic Regression does at `t = 0.50`) is operationally unsustainable.
3. Logistic Regression remains valuable as a fast, interpretable baseline or high-recall candidate—provided its decision threshold is raised substantially above `0.50`.

---

## 7. How Classification Thresholds Affect Business Decisions

Using the interactive threshold slider in `app.py` directly illustrates how threshold tuning aligns a fixed model with business costs:
- **Raising Logistic Regression's threshold from `0.50` to `0.85`:** Precision more than triples (`0.0586` $\rightarrow$ `0.1887`, `F1` rises from `0.1101` to `0.3113`) while Recall decreases modestly (`0.9184` $\rightarrow$ `0.8878`), dramatically cutting manual review workload.
- **Lowering Random Forest's threshold from `0.50` to `0.25`:** Recall increases (`0.8163` $\rightarrow$ `0.8571`, catching more fraud) while Precision shifts from `0.9195` to `0.7706` (`F1 = 0.8116`), a practical trade-off when high-value transactions justify extra verification.

---

## 8. Model Limitations and Final Conclusion

### Limitations
- **Temporal & Concept Drift:** The dataset spans two days of transactions without `Time`-ordered cross-validation; fraud patterns evolve rapidly in production.
- **PCA Anonymization:** Features `V1`–`V28` are anonymized PCA components, limiting domain-level explainability of individual triggers.
- **Probability Calibration:** `class_weight="balanced"` distorts predicted probability magnitudes (especially for Logistic Regression), so probabilities reflect weighted risk scores rather than true empirical fraud rates unless post-hoc calibrated.

### Final Conclusion
On real European cardholder fraud data, **Random Forest** outperformed **Logistic Regression** in precision (`0.9195`), F1-Score (`0.8649`), and Average Precision (`0.8664`), whereas **Logistic Regression** achieved higher Recall (`0.9184`) and ROC-AUC (`0.9714`) at the cost of heavy false-positive volume (`1,447` false alarms). Pairing imbalanced evaluation metrics (`PR-AUC`, `Precision`, `Recall`, `F1`) with interactive threshold analysis enables transparent, business-aligned fraud deployment.
