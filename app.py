import sqlite3
import joblib
import pandas as pd
import streamlit as st
from src.clean import clean_data, quality_report
from src.model import load_model
from src.explain import explain_customer
from src.segment import SEGMENT_NAMES

st.set_page_config(page_title="Customer Churn Analyzer", layout="wide")

@st.cache_resource
def load_models():
    return load_model(), joblib.load("models/segmenter.joblib")

pipe, seg = load_models()
expected = list(pipe.named_steps["pre"].feature_names_in_)

st.title("Customer Churn Analyzer")
st.write("Upload a customer CSV to get churn risk, segments, and the reasons behind each score.")

threshold = st.sidebar.slider("Risk threshold", 0.2, 0.8, 0.5, 0.05,
                              help="Lower catches more leavers but gives more false alarms")
use_sample = st.sidebar.checkbox("Use sample data")
file = st.file_uploader("Upload CSV", type="csv")

if use_sample:
    raw = pd.read_csv("data/sample_customers.csv")
elif file:
    raw = pd.read_csv(file)
else:
    st.info("Upload a CSV or tick 'Use sample data' in the sidebar.")
    st.stop()

st.subheader("Data quality")
st.json(quality_report(raw))

try:
    df = clean_data(raw).reset_index(drop=True)
except ValueError as e:
    st.error(str(e)); st.stop()

missing = [c for c in expected if c not in df.columns]
if missing:
    st.error(f"Your file is missing columns the model needs: {missing}"); st.stop()

X = df[expected]
df["churn_probability"] = pipe.predict_proba(X)[:, 1].round(3)
df["risk"] = (df["churn_probability"] >= threshold).map({True: "High", False: "Low"})
df["segment"] = [SEGMENT_NAMES[i] for i in seg.predict(df)]

c1, c2, c3 = st.columns(3)
c1.metric("Customers", len(df))
c2.metric("High-risk customers", int((df["risk"] == "High").sum()))
c3.metric("Average churn probability", f"{df['churn_probability'].mean():.1%}")

st.subheader("Segments")
summary = df.groupby("segment").agg(customers=("segment", "size"),
                                    avg_risk=("churn_probability", "mean"),
                                    avg_monthly=("MonthlyCharges", "mean")).round(2)
st.dataframe(summary, alt="Customer segment summary with counts, average churn risk, and average monthly charges")
st.bar_chart(summary["avg_risk"], alt="Average churn risk across customer segments")

st.subheader("Highest-risk customers")
top = df.sort_values("churn_probability", ascending=False).head(20)
st.dataframe(top, alt="Top 20 customers ranked by predicted churn probability")
st.download_button("Download full results", df.to_csv(index=False), "churn_results.csv")

conn = sqlite3.connect("data/uploads.db")
df.to_sql("scored_customers", conn, if_exists="replace", index=False)
conn.close()

st.subheader("Why is this customer at risk?")
idx = st.selectbox("Pick a customer (row number)", top.index)
row = X.loc[[idx]]

if st.button("Predict Churn Risk", type="primary"):
    prob = float(pipe.predict_proba(row)[0, 1])
    seg_id = int(seg.predict(row)[0])
    seg_name = SEGMENT_NAMES.get(seg_id, f"Segment {seg_id}")

    m1, m2, m3 = st.columns(3)
    m1.metric("Churn Probability", f"{prob:.1%}")
    m2.metric("Risk Level", "High Risk" if prob >= threshold else "Low Risk")
    m3.metric("Customer Segment", seg_name)

    st.subheader("Top Factors Driving This Prediction (SHAP)")
    st.dataframe(
        explain_customer(pipe, row),
        width="stretch",
        alt="Top SHAP feature contributions explaining the selected customer's churn risk",
    )
    