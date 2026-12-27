import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


DATA_PATH = "data/customers.csv"
SCORED_PATH = "data/scored_customers.csv"
METRICS_PATH = "data/model_metrics.csv"


@st.cache_data
def load_data():
    customers = pd.read_csv(DATA_PATH)
    scored = pd.read_csv(SCORED_PATH)
    metrics = pd.read_csv(METRICS_PATH)
    model = joblib.load("models/churn_model.joblib")
    return customers, scored, metrics, model


st.set_page_config(
    page_title="Customer Revenue Intelligence",
    page_icon="📊",
    layout="wide",
)

customers, scored, metrics, model = load_data()

st.title("Customer Revenue Intelligence")
st.caption("BI, analytics and machine learning for churn prevention")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Customers", f"{len(customers):,.0f}")
col2.metric("Churn rate", f"{customers['churn'].mean():.1%}")
col3.metric("Monthly revenue", f"${customers['monthly_charge'].sum():,.0f}")
col4.metric("At-risk monthly revenue", f"${scored.loc[scored['churn_probability'] >= 0.5, 'monthly_charge'].sum():,.0f}")

st.divider()

left, right = st.columns(2)
with left:
    st.subheader("Churn by contract")
    summary = customers.groupby(["contract", "churn"]).size().reset_index(name="customers")
    summary["churn"] = summary["churn"].map({0: "Retained", 1: "Churned"})
    fig = px.bar(summary, x="contract", y="customers", color="churn", barmode="group")
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Risk distribution")
    fig = px.histogram(scored, x="churn_probability", nbins=30, color_discrete_sequence=["#2f80ed"])
    fig.add_vline(x=0.5, line_dash="dash", line_color="#eb5757")
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Model comparison")
st.dataframe(metrics.round(4), use_container_width=True, hide_index=True)

st.subheader("High-risk customers")
priority = scored.sort_values("churn_probability", ascending=False).head(100)
priority = priority[[
    "customer_id",
    "tenure_months",
    "contract",
    "monthly_charge",
    "churn_probability",
]]
st.dataframe(priority.round({"churn_probability": 3}), use_container_width=True, hide_index=True)

csv = priority.to_csv(index=False).encode("utf-8")
st.download_button("Download priority list", csv, "priority_customers.csv", "text/csv")
