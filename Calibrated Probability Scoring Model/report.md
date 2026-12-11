# Calibrated Probability Scoring Model — Findings & Report

## 1. What Is Probability Calibration?

In binary classification, many models output scores between `0` and `1` via `predict_proba()`. However, those raw scores do not always represent true probabilities. **Probability calibration** is the process of adjusting a classifier's predicted scores so that they match observed real-world frequencies. Formally, a model is well-calibrated if, among all instances receiving a predicted probability of approximately $p$, roughly a fraction $p$ actually belong to the positive class (here, **malignant breast cancer**).

---

## 2. Why Calibrated Probabilities Are Important

Hard classification labels (`0` or `1`) discard uncertainty. When probabilities are well-calibrated:
- Decision-makers can set custom risk thresholds tailored to asymmetric costs (for example, lowering the biopsy threshold when missing a malignant case is far costlier than a false alarm).
- Predictions can be used directly in expected-value calculations (cost-benefit analysis, expected financial loss, or risk-stratified triage).
- Downstream users can trust what a `0.20` vs. `0.85` score actually means instead of treating scores merely as arbitrary rankings.

---

## 3. Differences Between Platt Scaling and Isotonic Regression

| Aspect | Platt Scaling (Sigmoid Calibration) | Isotonic Regression |
|---|---|---|
| **Approach** | Parametric (fits a 2-parameter logistic sigmoid curve) | Non-parametric (fits a monotonically increasing step function) |
| **Assumptions** | Assumes miscalibration follows an S-shaped (sigmoidal) distortion | Assumes only monotonicity (higher raw score $\rightarrow$ non-decreasing calibrated probability) |
| **Data Efficiency** | Works better on smaller calibration sets (only 2 parameters) | Requires larger calibration sets to learn smooth steps |
| **Risk on Small Data** | Can under-fit or shift slope if data is nearly linearly separable | Prone to overfitting and producing extreme `0.0` / `1.0` step predictions |

---

## 4. Experimental Setup and Actual Evaluation Results

- **Dataset:** Breast Cancer Wisconsin (569 samples, 30 numeric features; positive class = **Malignant**, 212 cases / 37.26%).
- **Stratified Split (`random_state=42`):**
  - Training set (60%): 341 samples (127 malignant, 37.24%)
  - Calibration set (20%): 114 samples (43 malignant, 37.72%)
  - Testing set (20%): 114 samples (42 malignant, 36.84%)
- **Leakage Prevention:** `StandardScaler` was fitted inside a `Pipeline` solely on the training set for Logistic Regression. Calibration models were fitted exclusively on the calibration set using `CalibratedClassifierCV` with `FrozenEstimator`. Final evaluation was performed solely on the untouched testing set using 10 equal-width probability bins for ECE.

### Evaluation Comparison Table (Test Set, $n = 114$)

| Model Variant | ECE (10 bins) $\downarrow$ | Brier Score $\downarrow$ | Log Loss $\downarrow$ | ROC-AUC $\uparrow$ |
|---|---:|---:|---:|---:|
| **Logistic Regression — Uncalibrated** | **0.0220** | 0.0239 | **0.0861** | **0.9940** |
| Logistic Regression — Platt Scaling | 0.0698 | 0.0286 | 0.1177 | **0.9940** |
| Logistic Regression — Isotonic Regression | 0.0245 | **0.0230** | 0.6460 | 0.9810 |
| Random Forest — Uncalibrated | 0.0617 | 0.0293 | 0.1179 | 0.9934 |
| Random Forest — Platt Scaling | 0.1561 | 0.0604 | 0.2274 | 0.9934 |
| Random Forest — Isotonic Regression | 0.0435 | 0.0283 | 0.3737 | 0.9864 |

---

## 5. Comparison of Uncalibrated and Calibrated Models

1. **Before Calibration:** Both classifiers ranked cases strongly (`ROC-AUC > 0.99`), but **Logistic Regression** was already much better calibrated (`ECE = 0.0220`, `Log Loss = 0.0861`) than **Random Forest** (`ECE = 0.0617`, `Log Loss = 0.1179`). Logistic Regression directly minimizes log-loss during training, whereas Random Forests average decision-tree leaf proportions, often producing conservative probabilities clustered away from `0` and `1` or uncalibrated confidence gaps.
2. **Effect of Platt Scaling:** On both models, Platt Scaling **worsened** ECE, Brier Score, and Log Loss (`LR ECE: 0.0220 -> 0.0698`; `RF ECE: 0.0617 -> 0.1561`) while leaving `ROC-AUC` unchanged (since a monotonic transform preserves ranking). With only `114` calibration samples and already well-separated classes, fitting an extra sigmoid flattened the predicted probabilities toward the center, introducing under-confidence.
3. **Effect of Isotonic Regression:**
   - For **Random Forest**, Isotonic Regression **improved** `ECE` (`0.0617 -> 0.0435`) and `Brier Score` (`0.0293 -> 0.0283`), and for **Logistic Regression** it slightly lowered `Brier Score` (`0.0239 -> 0.0230`).
   - However, Isotonic Regression **severely degraded Log Loss** for both models (`LR: 0.0861 -> 0.6460`; `RF: 0.1179 -> 0.3737`) and slightly lowered `ROC-AUC` (`LR: 0.9940 -> 0.9810`; `RF: 0.9934 -> 0.9864`). Inspection of the test predictions shows why: on `114` calibration points, Isotonic Regression learned coarse step functions (`3` unique probability values for LR with `72` exact `0.0`s and `41` exact `1.0`s; `11` unique values for RF with `65` exact `0.0`s and `35` exact `1.0`s). Even a single misclassified test instance assigned `0.0` or `1.0` receives an extreme log-loss penalty, and tied step values reduce ranking granularity.

### Which Model and Technique Performed Best?

Based on the full set of evaluation metrics, **Uncalibrated Logistic Regression** performed best overall (`ECE = 0.0220`, `Brier Score = 0.0239`, `Log Loss = 0.0861`, `ROC-AUC = 0.9940`). Among calibration methods applied to the miscalibrated **Random Forest**, **Isotonic Regression** improved `ECE` and `Brier Score`, whereas **Platt Scaling** degraded calibration on this small calibration split.

---

## 6. Importance of Calibrated Probabilities Across Domains

- **Healthcare:** Diagnostic and triage models (such as breast cancer malignancy risk) must provide reliable probability estimates so clinicians can balance invasive follow-up procedures against missed diagnoses and communicate true patient risk.
- **Finance:** Credit risk, loan default, and fraud models use calibrated probabilities directly in expected-loss formulas ($\text{PD} \times \text{LGD} \times \text{EAD}$), pricing, and regulatory capital estimation.
- **Marketing:** Churn prediction and conversion uplift models rely on calibrated probabilities to decide whether a customer's expected incremental revenue justifies outreach or discount costs.

---

## 7. Limitations of Probability Calibration

- **Calibration Sample Size Sensitivity:** Holding out a small calibration split (e.g., 114 samples) can cause non-parametric Isotonic Regression to overfit into coarse steps with extreme `0.0` / `1.0` outputs, and can cause Platt Scaling to mis-estimate slope/intercept parameters.
- **Diminishing or Negative Returns on Well-Calibrated Models:** Models that directly optimize proper scoring rules (like Logistic Regression minimizing log-loss) may already be well-calibrated; extra post-hoc calibration can add variance rather than improve accuracy.
- **Trade-offs Across Metrics:** Improving ECE or Brier Score does not guarantee lower Log Loss (especially when calibration outputs exact `0.0` or `1.0` probabilities) or higher ROC-AUC.
- **Distribution Shift:** Calibrators assume future deployment data has the same class prevalence and feature distribution as the calibration set.

---

## 8. Final Conclusion

This project demonstrated how to build an end-to-end, leakage-free probability scoring workflow using stratified 60/20/20 splits and post-hoc calibration. Crucially, our actual results show that **calibration does not blindly improve every model**: **Uncalibrated Logistic Regression** achieved the strongest overall performance (`ECE = 0.0220`, `Log Loss = 0.0861`, `ROC-AUC = 0.9940`), while **Isotonic Regression** reduced Random Forest's `ECE` (`0.0617` to `0.0435`) and `Brier Score` (`0.0293` to `0.0283`) at the cost of `Log Loss` due to small-sample step overfitting. Evaluating multiple proper scoring rules alongside calibration curves is essential before deploying calibrated probabilities in practice.
