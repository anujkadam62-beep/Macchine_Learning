"""Interactive Model Card & Evaluation Dashboard for Credit Card Fraud Detection."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

st.set_page_config(
    page_title="Fraud Detection Model Card & Evaluation Dashboard",
    layout="wide",
)

# Relative asset paths (falls back to script directory if launched outside task2/)
PROJECT_DIR = Path(".") if Path("results/predictions.csv").exists() else Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "creditcard.csv"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

REQUIRED_FILES = {
    "Dataset": DATA_PATH,
    "Logistic Regression model": MODELS_DIR / "logistic_regression.joblib",
    "Random Forest model": MODELS_DIR / "random_forest.joblib",
    "Evaluation metrics": RESULTS_DIR / "metrics.csv",
    "Test predictions": RESULTS_DIR / "predictions.csv",
}


def validate_required_files():
    """Verify all required data, model, and evaluation files exist."""
    missing = [f"- **{label}**: `{path}`" for label, path in REQUIRED_FILES.items() if not path.exists()]
    if missing:
        st.error(
            "Required project files are missing. Please place `creditcard.csv` in `task2/data/` "
            "and execute `model_evaluation.ipynb` before launching the dashboard.\n\n"
            + "\n".join(missing)
        )
        st.stop()


@st.cache_data
def load_dataset_stats(data_path: Path):
    """Load class counts from the original dataset without retaining all features in memory."""
    class_series = pd.read_csv(data_path, usecols=["Class"])["Class"]
    total = int(len(class_series))
    legit = int((class_series == 0).sum())
    fraud = int((class_series == 1).sum())
    ratio = legit / fraud if fraud > 0 else 0.0
    return total, legit, fraud, ratio


@st.cache_data
def load_evaluation_artifacts(metrics_path: Path, preds_path: Path):
    """Load precomputed baseline metrics and test-set probability predictions."""
    metrics_df = pd.read_csv(metrics_path)
    preds_df = pd.read_csv(preds_path)
    return metrics_df, preds_df


@st.cache_resource
def load_saved_models(lr_path: Path, rf_path: Path):
    """Load persisted joblib models to verify artifacts without retraining."""
    lr_model = joblib.load(lr_path)
    rf_model = joblib.load(rf_path)
    return {"Logistic Regression": lr_model, "Random Forest": rf_model}


def compute_threshold_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float):
    """Compute threshold-dependent and threshold-independent evaluation metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1-Score": float(f1_score(y_true, y_pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_true, y_prob)),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Average Precision": float(average_precision_score(y_true, y_prob)),
        "cm": cm,
    }


def render_model_card(model_name: str, baseline_row: pd.Series):
    """Display a concise, structured model card for the selected classifier."""
    cards = {
        "Logistic Regression": {
            "description": (
                "Linear binary classifier wrapped in a Scikit-learn `Pipeline` with `StandardScaler` "
                "to standardize PCA features (`V1`–`V28`) and transaction `Amount`."
            ),
            "methodology": (
                "Trained on an 80% stratified training split (`227,845` transactions, `394` fraud cases) "
                "with `max_iter=1000` and `random_state=42`, evaluated on an untouched 20% test split (`56,962` transactions)."
            ),
            "imbalance": "`class_weight='balanced'` + stratified train-test splitting + leakage-free `StandardScaler` pipeline.",
            "intended_use": (
                "High-recall fraud screening where missing a fraudulent transaction is far costlier than reviewing false alerts, "
                "or as a fast, interpretable baseline when threshold tuning is applied."
            ),
            "strengths": (
                "Fast training and inference, strong probability ranking (`ROC-AUC`), high baseline recall (`91.84%` at `t=0.50`), "
                "and transparent linear feature coefficients."
            ),
            "limitations": (
                "Assumes a linear decision boundary; with `class_weight='balanced'` at `t=0.50`, produces many false positives "
                "(`Precision = 5.86%`), creating high manual-review volume unless the threshold is raised."
            ),
            "risks": (
                "Customer friction and card-block fatigue from frequent false positives at low thresholds; "
                "non-linear fraud patterns may remain undetected."
            ),
        },
        "Random Forest": {
            "description": (
                "Ensemble of `100` decision trees (`RandomForestClassifier`) capturing non-linear interactions "
                "across anonymized transaction components and transaction amounts."
            ),
            "methodology": (
                "Trained on the identical 80% stratified training split (`227,845` transactions) with `n_estimators=100` "
                "and `random_state=42`, evaluated on the untouched 20% test split (`56,962` transactions)."
            ),
            "imbalance": "`class_weight='balanced'` + stratified train-test splitting.",
            "intended_use": (
                "Production-style automated fraud detection requiring high precision (`91.95%` at `t=0.50`) "
                "to minimize false declines while retaining strong fraud capture."
            ),
            "strengths": (
                "Strong `F1-Score` (`0.8649`) and `Average Precision` (`0.8664`), very low false-positive rate at default threshold, "
                "and invariance to feature scaling."
            ),
            "limitations": (
                "Slower training and larger serialized artifact than Logistic Regression; less interpretable than linear weights; "
                "baseline recall (`81.63%`) misses `18` of `98` test frauds unless threshold is lowered."
            ),
            "risks": (
                "Concept drift as fraudsters adapt tactics; tree probability estimates can cluster near `0`/`1`, "
                "requiring periodic retraining and threshold monitoring."
            ),
        },
    }

    info = cards[model_name]
    st.markdown(f"#### Model Card: {model_name}")
    st.markdown(f"**Description:** {info['description']}")
    st.markdown(f"**Dataset & Training Methodology:** {info['methodology']}")
    st.markdown(f"**Class Imbalance Handling:** {info['imbalance']}")
    st.markdown(
        "**Baseline Evaluation Metrics (`t = 0.50`):** "
        f"Precision: `{baseline_row['Precision']:.4f}` | "
        f"Recall: `{baseline_row['Recall']:.4f}` | "
        f"F1-Score: `{baseline_row['F1-Score']:.4f}` | "
        f"ROC-AUC: `{baseline_row['ROC-AUC']:.4f}` | "
        f"Accuracy: `{baseline_row['Accuracy']:.4f}` | "
        f"Average Precision: `{baseline_row['Average Precision']:.4f}`"
    )
    st.markdown(f"**Intended Use:** {info['intended_use']}")
    st.markdown(f"**Strengths:** {info['strengths']}")
    st.markdown(f"**Limitations:** {info['limitations']}")
    st.markdown(f"**Potential Risks & Failure Cases:** {info['risks']}")


# --- Application Start ---
validate_required_files()
total_tx, legit_tx, fraud_tx, imbalance_ratio = load_dataset_stats(REQUIRED_FILES["Dataset"])
metrics_df, preds_df = load_evaluation_artifacts(
    REQUIRED_FILES["Evaluation metrics"], REQUIRED_FILES["Test predictions"]
)
_loaded_models = load_saved_models(
    REQUIRED_FILES["Logistic Regression model"], REQUIRED_FILES["Random Forest model"]
)

st.title("Credit Card Fraud Detection — Model Evaluation Dashboard")
st.caption(
    "Interactive comparison of Logistic Regression and Random Forest trained on real European cardholder transactions "
    "(80% train / 20% test stratified split, `random_state=42`)."
)

# Sidebar Controls
st.sidebar.header("Dashboard Controls")
selected_model = st.sidebar.selectbox(
    "Select Model to Inspect",
    options=["Logistic Regression", "Random Forest"],
    index=1,
)
threshold = st.sidebar.slider(
    "Classification Threshold",
    min_value=0.01,
    max_value=0.99,
    value=0.50,
    step=0.01,
    help="Transactions with predicted fraud probability >= threshold are flagged as Fraud (1).",
)
st.sidebar.info(
    "Adjusting the threshold updates Precision, Recall, F1-Score, Accuracy, and the Confusion Matrix dynamically. "
    "ROC-AUC and Average Precision depend only on probability rankings."
)

# 1. Dataset Overview & Class Distribution
st.header("1. Dataset Overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Transactions", f"{total_tx:,}")
c2.metric("Legitimate Transactions (0)", f"{legit_tx:,}")
c3.metric("Fraudulent Transactions (1)", f"{fraud_tx:,}")
c4.metric("Imbalance Ratio (Legit : Fraud)", f"{imbalance_ratio:.1f} : 1")

dist_df = pd.DataFrame({
    "Class": ["Legitimate (0)", "Fraudulent (1)"],
    "Transactions": [legit_tx, fraud_tx],
    "Share": [f"{legit_tx / total_tx:.4%}", f"{fraud_tx / total_tx:.4%}"],
})
fig_dist = px.bar(
    dist_df,
    x="Class",
    y="Transactions",
    color="Class",
    text="Share",
    log_y=True,
    color_discrete_map={"Legitimate (0)": "#2E86AB", "Fraudulent (1)": "#D64550"},
    title="Class Distribution (Log Scale)",
)
fig_dist.update_traces(textposition="outside")
fig_dist.update_layout(showlegend=False, height=340, yaxis_title="Transactions (Log Scale)")
st.plotly_chart(fig_dist, width="stretch")

# 2. Interactive Model Inspection & Threshold Evaluation
st.header(f"2. Model Inspection — {selected_model} (Threshold = {threshold:.2f})")

y_true = preds_df["y_true"].to_numpy()
prob_col_map = {"Logistic Regression": "lr_prob", "Random Forest": "rf_prob"}

lr_eval = compute_threshold_metrics(y_true, preds_df["lr_prob"].to_numpy(), threshold)
rf_eval = compute_threshold_metrics(y_true, preds_df["rf_prob"].to_numpy(), threshold)
active_eval = lr_eval if selected_model == "Logistic Regression" else rf_eval

m1, m2, m3, m4 = st.columns(4)
m1.metric("Precision", f"{active_eval['Precision']:.4f}")
m2.metric("Recall", f"{active_eval['Recall']:.4f}")
m3.metric("F1-Score", f"{active_eval['F1-Score']:.4f}")
m4.metric("ROC-AUC", f"{active_eval['ROC-AUC']:.4f}")

col_cm, col_info = st.columns([1.2, 1.0])
with col_cm:
    cm = active_eval["cm"]
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    cm_text = [
        [f"TN: {tn:,}", f"FP: {fp:,}"],
        [f"FN: {fn:,}", f"TP: {tp:,}"],
    ]
    fig_cm = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=["Predicted Legitimate (0)", "Predicted Fraud (1)"],
            y=["Actual Legitimate (0)", "Actual Fraud (1)"],
            text=cm_text,
            texttemplate="%{text}",
            textfont={"size": 14},
            colorscale="Blues",
            showscale=True,
        )
    )
    fig_cm.update_layout(
        title=f"Confusion Matrix — {selected_model} (t = {threshold:.2f})",
        yaxis_autorange="reversed",
        height=380,
    )
    st.plotly_chart(fig_cm, width="stretch")

with col_info:
    st.subheader("Threshold Business Breakdown")
    st.write(f"**Test Set Size:** `{len(y_true):,}` transactions (`{int(y_true.sum()):,}` actual frauds)")
    st.write(f"- **True Positives (Frauds Caught):** `{tp:,}`")
    st.write(f"- **False Negatives (Frauds Missed):** `{fn:,}`")
    st.write(f"- **False Positives (Legitimate Flagged):** `{fp:,}`")
    st.write(f"- **True Negatives (Legitimate Cleared):** `{tn:,}`")
    st.write(f"- **Accuracy:** `{active_eval['Accuracy']:.4f}`")
    st.write(f"- **Average Precision (PR-AUC):** `{active_eval['Average Precision']:.4f}`")

# 3. ROC & Precision-Recall Curves (Both Models)
st.header("3. ROC and Precision-Recall Curves")
col_roc, col_pr = st.columns(2)

with col_roc:
    fig_roc = go.Figure()
    for name, col, color in [
        ("Logistic Regression", "lr_prob", "#2E86AB"),
        ("Random Forest", "rf_prob", "#2CA02C"),
    ]:
        fpr, tpr, _ = roc_curve(y_true, preds_df[col])
        auc_score = roc_auc_score(y_true, preds_df[col])
        fig_roc.add_trace(
            go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC = {auc_score:.4f})", line=dict(color=color, width=2.5))
        )
    fig_roc.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Classifier", line=dict(color="gray", dash="dash"))
    )
    fig_roc.update_layout(
        title="ROC Curve Comparison",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate (Recall)",
        height=420,
        legend=dict(x=0.45, y=0.08),
    )
    st.plotly_chart(fig_roc, width="stretch")

with col_pr:
    fig_pr = go.Figure()
    baseline_prev = float(y_true.mean())
    for name, col, color in [
        ("Logistic Regression", "lr_prob", "#2E86AB"),
        ("Random Forest", "rf_prob", "#2CA02C"),
    ]:
        prec, rec, _ = precision_recall_curve(y_true, preds_df[col])
        ap_score = average_precision_score(y_true, preds_df[col])
        fig_pr.add_trace(
            go.Scatter(x=rec, y=prec, mode="lines", name=f"{name} (AP = {ap_score:.4f})", line=dict(color=color, width=2.5))
        )
    fig_pr.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[baseline_prev, baseline_prev],
            mode="lines",
            name=f"Baseline Prevalence ({baseline_prev:.4f})",
            line=dict(color="gray", dash="dash"),
        )
    )
    fig_pr.update_layout(
        title="Precision-Recall Curve Comparison",
        xaxis_title="Recall",
        yaxis_title="Precision",
        height=420,
        legend=dict(x=0.05, y=0.08),
    )
    st.plotly_chart(fig_pr, width="stretch")

# 4. Metrics Comparison Table & Bar Chart
st.header("4. Side-by-Side Model Comparison")

dynamic_rows = []
for name, eval_dict in [("Logistic Regression", lr_eval), ("Random Forest", rf_eval)]:
    dynamic_rows.append({
        "Model": name,
        "Precision": eval_dict["Precision"],
        "Recall": eval_dict["Recall"],
        "F1-Score": eval_dict["F1-Score"],
        "ROC-AUC": eval_dict["ROC-AUC"],
        "Accuracy": eval_dict["Accuracy"],
        "Average Precision": eval_dict["Average Precision"],
    })
dynamic_df = pd.DataFrame(dynamic_rows)

st.subheader(f"Evaluation Metrics at Current Threshold (t = {threshold:.2f})")
st.dataframe(
    dynamic_df.style.format({col: "{:.4f}" for col in dynamic_df.columns if col != "Model"}),
    width="stretch",
    hide_index=True,
)

melted_df = dynamic_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
fig_bar = px.bar(
    melted_df,
    x="Metric",
    y="Score",
    color="Model",
    barmode="group",
    text_auto=".3f",
    color_discrete_map={"Logistic Regression": "#2E86AB", "Random Forest": "#2CA02C"},
    title=f"Metrics Comparison Bar Chart (Threshold = {threshold:.2f})",
)
fig_bar.update_layout(yaxis_range=[0, 1.12], height=420)
st.plotly_chart(fig_bar, width="stretch")

with st.expander("View Saved Baseline Metrics Table (Default Threshold = 0.50)"):
    st.dataframe(
        metrics_df.style.format({col: "{:.4f}" for col in metrics_df.columns if col != "Model"}),
        width="stretch",
        hide_index=True,
    )

# 5. Model Cards
st.header("5. Model Cards")
card_col1, card_col2 = st.columns(2)
lr_base = metrics_df.loc[metrics_df["Model"] == "Logistic Regression"].iloc[0]
rf_base = metrics_df.loc[metrics_df["Model"] == "Random Forest"].iloc[0]

with card_col1:
    with st.container(border=True):
        render_model_card("Logistic Regression", lr_base)

with card_col2:
    with st.container(border=True):
        render_model_card("Random Forest", rf_base)
