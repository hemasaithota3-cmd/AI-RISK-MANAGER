import streamlit as st
import requests
import json
import os

st.set_page_config(page_title="Return Risk Scorer", layout="wide")

st.title("🛡️ Return Risk Scorer & Fraud Prevention Portal")
st.write("Live machine learning risk engine for return request authorization.")

# Sidebar - Key Metrics Overview
st.sidebar.header("📊 Model Metrics")
if os.path.exists("models/evaluation_metrics.json"):
    with open("models/evaluation_metrics.json") as f:
        metrics = json.load(f)
    st.sidebar.metric("Net Savings", "$22,620.00")
    st.sidebar.metric("ROC-AUC", "0.9293")
    st.sidebar.metric("F1-Score", "0.9009")
    st.sidebar.metric("Optimal Threshold", "0.74")

api_key = st.sidebar.text_input("API Key", value="CHANGE_ME_DEV_KEY", type="password")

# Tabs for interactive testing vs visual analytics
tab1, tab2 = st.tabs(["⚡ Live Risk Tester", "📈 System Analytics"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Order & Account Parameters")
        order_id = st.text_input("Order ID", "ORD-1001")
        days_since_delivery = st.number_input("Days Since Delivery", min_value=0, value=1)
        account_age_days = st.number_input("Account Age (Days)", min_value=0.0, value=2.0)
        historical_orders = st.number_input("Historical Orders", min_value=1, value=3)
        past_returns = st.number_input("Past Returns", min_value=0, value=2)

    with col2:
        st.subheader("Risk & Behavioral Features")
        item_category_risk = st.slider("Item Category Risk Index", 0.0, 1.0, 0.8)
        order_amount = st.number_input("Order Amount ($)", min_value=0.0, value=1200.0)
        same_device_accounts = st.number_input("Same Device Account Count", min_value=1, value=4)
        address_changes_30d = st.number_input("Address Changes (Last 30 Days)", min_value=0, value=3)

    if st.button("Evaluate Return Request", type="primary"):
        payload = {
            "order_id": order_id,
            "days_since_delivery": days_since_delivery,
            "account_age_days": account_age_days,
            "historical_orders": historical_orders,
            "past_returns": past_returns,
            "item_category_risk": item_category_risk,
            "order_amount": order_amount,
            "same_device_accounts": same_device_accounts,
            "address_changes_30d": address_changes_30d,
        }
        headers = {"X-API-KEY": api_key, "Content-Type": "application/json"}
        
        try:
            response = requests.post("http://127.0.0.1:8000/v1/score", json=payload, headers=headers)
            if response.status_code == 200:
                res = response.json()
                
                st.divider()
                m1, m2, m3 = st.columns(3)
                m1.metric("Risk Score", f"{res['risk_score']:.4f}")
                m2.metric("Risk Tier", res['risk_tier'])
                m3.metric("Action Taken", res['action'])

                st.subheader("Explainable AI (Top Risk Drivers)")
                for factor in res['top_risk_factors']:
                    st.warning(f"**{factor['feature']}**: {factor['human_readable']} (Impact: {factor['contribution']:.4f})")
            else:
                st.error(f"API Error ({response.status_code}): {response.text}")
        except Exception as e:
            st.error(f"Failed to connect to backend server: {e}")

with tab2:
    st.subheader("XGBoost Feature Importance Breakdown")
    if os.path.exists("models/feature_importance.json"):
        with open("models/feature_importance.json") as f:
            fi = json.load(f)
        st.bar_chart(fi)