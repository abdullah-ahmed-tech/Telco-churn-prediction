"""
07_dashboard.py
Interactive Streamlit dashboard for Telco Customer Churn prediction.
Allows user to explore individual predictions and SHAP explanations.

Usage:
    streamlit run scripts/07_dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
from xgboost import XGBClassifier
from pathlib import Path

# ----- Page Config -----
st.set_page_config(
    page_title="Churn Prediction Dashboard",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----- Paths & Load Data -----
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

@st.cache_data(ttl=3600)
def load_data():
    X_train = pd.read_csv(PROCESSED_DIR / "X_train_sm.csv")
    y_train = pd.read_csv(PROCESSED_DIR / "y_train_sm.csv").squeeze()
    X_test = pd.read_csv(PROCESSED_DIR / "X_test.csv")
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv").squeeze()
    df_clean = pd.read_csv(PROCESSED_DIR / "telco_churn_clean.csv")
    feature_names = X_train.columns.tolist()
    return X_train, y_train, X_test, y_test, df_clean, feature_names

X_train, y_train, X_test, y_test, df_clean, feature_names = load_data()

# ----- Train Model (cached) -----
@st.cache_resource
def train_model():
    model = XGBClassifier(n_estimators=100, use_label_encoder=False,
                          eval_metric='logloss', random_state=42)
    model.fit(X_train, y_train)
    return model

model = train_model()

# ----- SHAP Explainer (cached) -----
@st.cache_resource
def get_explainer(_model):
    return shap.TreeExplainer(_model)

explainer = get_explainer(model)
shap_values_test = explainer.shap_values(X_test)

# ===================== Sidebar =====================
st.sidebar.title("📊 Navigation")
page = st.sidebar.radio("Select View", ["📈 Model Overview", "🔍 Individual Prediction"])

# ===================== Model Overview Page =====================
if page == "📈 Model Overview":
    st.title("📉 Customer Churn Prediction – Model Overview")
    st.markdown("### XGBoost Model Performance on Test Data")

    # Metrics
    y_pred = model.predict(X_test)
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.3f}")
    col2.metric("Precision", f"{precision_score(y_test, y_pred):.3f}")
    col3.metric("Recall", f"{recall_score(y_test, y_pred):.3f}")
    col4.metric("F1-Score", f"{f1_score(y_test, y_pred):.3f}")
    col5.metric("ROC-AUC", f"{roc_auc_score(y_test, model.predict_proba(X_test)[:,1]):.3f}")

    st.markdown("---")

    # SHAP Feature Importance (Bar)
    st.subheader("🔝 Top Features Influencing Churn (SHAP Importance)")
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(shap_values_test, X_test, plot_type="bar", show=False, feature_names=feature_names)
    plt.tight_layout()
    st.pyplot(fig)

    # Churn Rate by Contract Type (from clean data)
    st.subheader("📊 Churn Rate by Contract Type")
    contract_churn = df_clean.groupby('Contract')['Churn'].mean().reset_index()
    contract_churn['Churn'] *= 100
    st.bar_chart(contract_churn.set_index('Contract'))

# ===================== Individual Prediction Page =====================
else:
    st.title("🔍 Individual Customer Churn Prediction")
    st.markdown("Select a customer from the test set or manually adjust features to explore the prediction.")

    # Option to select a test customer or manual input
    mode = st.radio("Input Mode", ["Select from Test Set", "Manual Input"])

    if mode == "Select from Test Set":
        # Select a customer index
        idx = st.slider("Select Test Customer Index", 0, len(X_test)-1, 0)
        customer_data = X_test.iloc[[idx]]
        actual_churn = y_test.iloc[idx]
    else:
        # Manual input for key features (we'll only show most important ones)
        # For simplicity, we'll use default values and let user tweak numeric features
        st.warning("Manual input for all features is complex. Showing key numeric features.")
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        MonthlyCharges = st.slider("Monthly Charges ($)", 18.0, 120.0, 70.0)
        TotalCharges = tenure * MonthlyCharges  # approximate
        # For categorical, we'll use pre-encoded values from a template
        # We'll just use a random row from test set as template and override numeric
        template = X_test.iloc[[0]].copy()
        template['tenure'] = tenure
        template['MonthlyCharges'] = MonthlyCharges
        template['TotalCharges'] = TotalCharges
        customer_data = template
        actual_churn = None

    # ---- Prediction ----
    proba = model.predict_proba(customer_data)[0]
    pred = model.predict(customer_data)[0]

    col_pred, col_gauge = st.columns([1, 2])
    with col_pred:
        st.metric("Prediction", "CHURN" if pred == 1 else "STAY",
                 delta=f"{proba[1]*100:.1f}% churn probability")
        if actual_churn is not None:
            st.caption(f"Actual: {'CHURN' if actual_churn == 1 else 'STAY'}")

    with col_gauge:
        # Simple gauge using progress bar
        st.progress(float(proba[1]))
        st.caption(f"Churn Probability: {proba[1]*100:.1f}%")

    # ---- SHAP Waterfall Plot for this Customer ----
    st.subheader("🔬 Why did the model make this prediction? (SHAP Waterfall)")
    shap_values_customer = explainer.shap_values(customer_data)

    # The expected value is the base rate
    expected_value = explainer.expected_value
    if isinstance(expected_value, np.ndarray):
        expected_value = expected_value[1] if len(expected_value) > 1 else expected_value[0]

    fig, ax = plt.subplots(figsize=(10, 6))
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_values_customer[0],
            base_values=expected_value,
            data=customer_data.values[0],
            feature_names=feature_names
        ),
        max_display=10,
        show=False
    )
    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("---")
    st.subheader("📋 Customer Feature Values")
    # Display feature values (transpose for readability, show top 15 important)
    st.dataframe(customer_data[feature_names[:15]].T.rename(columns={0: "Value"}))